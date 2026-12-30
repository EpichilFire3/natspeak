"""Read numbers, dates, times, money, phone numbers and abbreviations as words, in hi, mr, gu and en.

This module finds the values in running text; spoken.py knows how to say them. `normalize` says them in
natural speech, style v3 (docs/natural-speech.md): `_find` lists the values, `style_v3` has the words.
style="v1" is the older reading. The aligners and the segmenter (through `spoken_tokens`), the syllable counts
and the stored benchmark runs depend on its words, so they name it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from . import ranges, shorthand, spoken, style_v3
from .spoken import GU, HI, MR, WORDS  # noqa: F401  (the tables are part of this module's interface)
from .tokens import DEVA, GUJR, TOKEN_RE, is_latin

NEEDS_NATIVE_REVIEW = True

# "|" marks which part each token of the abbreviation is read as: कि -> किलो, मी -> मीटर.
ABBREVIATIONS = {
    "hi": {
        "कि.मी.": "किलो|मीटर",
        "कि.ग्रा.": "किलो|ग्राम",
        "डॉ.": "डॉक्टर",
        "प्रो.": "प्रोफ़ेसर",
        "रु.": "रुपये",
        "सं.": "संख्या",
        "ई.": "ईस्वी",
    },
    "mr": {
        "कि.मी.": "किलो|मीटर",
        "कि.ग्रॅ.": "किलो|ग्रॅम",
        "डॉ.": "डॉक्टर",
        "प्रा.": "प्राध्यापक",
        "रु.": "रुपये",
        "क्र.": "क्रमांक",
        "इ.स.": "इसवी| सन",
        "इ.": "इत्यादी",
    },
    "gu": {
        "કિ.મી.": "કિલો|મીટર",
        "કિ.ગ્રા.": "કિલો|ગ્રામ",
        "ડૉ.": "ડૉક્ટર",
        "પ્રો.": "પ્રોફેસર",
        "રૂ.": "રૂપિયા",
        "નં.": "નંબર",
    },
    "en": {"Dr.": "Doctor", "Prof.": "Professor", "Rs.": "rupees", "No.": "number"},
}


@dataclass(frozen=True)
class NormalizedText:
    text: str
    latin_words: list[str] = field(default_factory=list)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def number_to_words(n: int, language: str, year: bool = False) -> str:
    """Cardinal number in words, in the Indian system. year=True reads 1947 as "nineteen hundred..."."""
    return spoken.cardinal(n, language, year)


def _ascii(s: str) -> str:
    return "".join(str(int(c)) if c.isdecimal() else c for c in s)


def _number(token: str, language: str, money: bool = False) -> tuple[str, str]:
    """(number in words, unit word or ""). money=True: the currency is said by another token."""
    w = WORDS[spoken.lang_code(language)]
    s = _ascii(token)
    unit = ""
    for sym in "₹$%":
        if sym in s:
            unit, s = w[sym], s.replace(sym, "")
    whole, _, frac = s.strip().partition(".")
    # In Indian English a bare 1273 is usually a count, so only the Indic languages read it as a year.
    plain = len(whole) == 4 and not unit and not frac and not money and spoken.lang_code(language) != "en"
    digits = whole.replace(",", "")
    if len(digits) > 9 or (len(digits) > 1 and digits[0] == "0"):  # long numbers and codes
        out = spoken.digits(digits, language)
    else:
        out = number_to_words(int(digits), language, year=plain)
    if frac:
        out += f" {w['point']} " + spoken.digits(frac, language)
    return out, unit


def _money(token: str, language: str) -> str:
    """A rupee amount with paise, "₹12.50"; "" when the token is not one."""
    m = re.fullmatch(r"(?:₹\s?)?([\d,]+\.\d{2})", _ascii(token))
    if not m or int(float(m[1].replace(",", ""))) > spoken.MAX_NUMBER:
        return ""
    return spoken.amount(m[1], language)


def _date(token: str, language: str) -> str:
    d, mo, y = (int(x) for x in re.split("[/.-]", _ascii(token)))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return " ".join(number_to_words(x, language) for x in (d, mo, y))
    if y < 100:
        y += 2000 if y < 50 else 1900
    return spoken.date(f"{y:04d}-{mo:02d}-{d:02d}", language)


def _time(hour: int, minute: int, language: str, before: str, after: str) -> tuple[str, str]:
    """(reading without its last word, last word). `before` and `after` are the neighbouring words."""
    lang = spoken.lang_code(language)
    part = ""
    if hour == 0 or hour > 12:  # nobody says "seventeen o'clock": give the 12h hour and the part of day
        if before not in {_nfc(p) for p in spoken.DAY_PARTS[lang]} and after not in ("am", "pm"):
            part = spoken.day_part(hour, language)
        hour = hour % 12 or 12
    head, last = spoken.clock_reading(hour, minute, language)
    if lang == "en":
        if last == "o'clock" and after in ("am", "pm"):
            head, last = "", head
        if part:
            head, last = f"{head} {last}".strip(), part
    elif part:
        head = f"{part} {head}"
    return head, last


@dataclass
class SpokenToken:
    """One token of the original text and the words it is read as (never empty)."""

    char_start: int
    char_end: int
    text: str
    resume: int  # where the original text continues: after the dot of an abbreviation
    glued: bool = False  # a later part of an abbreviation: the gap before it is not text


_CLOCK_WORDS = {_nfc(w) for w in ("बजे", "वाजता", "વાગ્યે", "વાગે", "o'clock", "o\u2019clock")}
_MULTIPLIERS = {
    _nfc(w)
    for w in (
        "सौ हज़ार हजार लाख करोड़ अरब कोटी अब्ज સો હજાર લાખ કરોડ અબજ hundred thousand lakh lakhs crore crores"
    ).split()
}
_CURRENCY_WORDS = {_nfc(w) for w in ("Rs", "INR", "रु", "રૂ")}
_CODE_WORDS = {_nfc(w) for w in ("otp", "pin", "cvv", "ओटीपी", "पिन", "ઓટીપી", "પિન")}
# Indian mobile numbers: ten digits starting 6-9, plain or grouped 5+5, with or without +91.
_PHONE_RE = re.compile(
    r"(?<![\d₹$.,/:])(?<!\d[ -])(?:\+\s?[9९૯][1१૧][\s-]?)?[6-9६-९૬-૯]\d{4}[\s-]?\d{5}(?![\d/:]|[.,]\d)"
)
# Toll-free (1800, 1860) and landline numbers with their STD code (022 4100 8800): read digit by digit.
_SERVICE_PHONE_RE = re.compile(
    r"(?<![\d₹$.,/:])(?<!\d[ -])"
    r"(?:[1१૧][8८૮][06०६૦૬][0०૦][\s-]?\d{3}[\s-]?\d{3,4}|[0०૦]\d{2,4}[\s-]\d{3,4}[\s-]?\d{3,4})"
    r"(?![\d/:]|[.,]\d)"
)
_LATIN = "A-Za-z"
_ORDINAL_SUFFIX = re.compile(r"(?:st|nd|rd|th)(?![A-Za-z])")
_AMPM = re.compile(r"\s*([AaPp])\.?\s?[Mm](?![A-Za-z])")


def spoken_tokens(text: str, language: str) -> list[SpokenToken]:
    """How each token of tokenize_words(text) is read, one entry per token.

    A unit already written after a number is not said twice (10:30 बजे), and a currency goes after
    the multiplier (₹50 करोड़). A token is never left without a word: in "10:30 बजे" the second
    token carries the last word, मिनट, and in "Rs. 500" the currency is said by the number's token.
    """
    lang = spoken.lang_code(language)
    w = WORDS[lang]
    abbreviations = ABBREVIATIONS[lang]
    pattern = "|".join(re.escape(a) for a in sorted(abbreviations, key=len, reverse=True))
    found = {m.start(): m for m in re.finditer(rf"(?<![{DEVA}\u0a80-\u0aff{_LATIN}])(?:{pattern})", text)}
    phones = [m.span() for pattern in (_PHONE_RE, _SERVICE_PHONE_RE) for m in pattern.finditer(text)]
    tokens = list(TOKEN_RE.finditer(text))
    out: list[SpokenToken] = []

    def following(i: int) -> str:
        """The next token if only spaces separate it from token i."""
        if i + 1 < len(tokens) and not text[tokens[i].end() : tokens[i + 1].start()].strip():
            return _nfc(tokens[i + 1][0])
        return ""

    def preceding(i: int) -> str:
        return _nfc(tokens[i - 1][0]) if i else ""

    def emit(m: re.Match, said: str) -> None:
        out.append(SpokenToken(m.start(), m.end(), said, m.end()))

    def amount_of(i: int) -> str:
        """Words for the number at token i when its currency is written before it."""
        return _money(tokens[i][0], language) or ""

    i = 0
    while i < len(tokens):
        m = tokens[i]
        a, b = m.span()
        word = _nfc(m[0])

        # "Rs. 500": said as the number and then the currency.
        if (
            word in _CURRENCY_WORDS
            and i + 1 < len(tokens)
            and tokens[i + 1]["number"]
            and text[b : tokens[i + 1].start()].strip() in ("", ".")
            and not any(s in tokens[i + 1][0] for s in "₹$%")
            # "Rs. 5 लाख रुपये" already says the currency: leave that rare form to the ordinary path
            and not (following(i + 1) in _MULTIPLIERS and following(i + 2) == _nfc(w["₹"]))
        ):
            nxt = tokens[i + 1]
            after = following(i + 1)
            # "Rs. 12.50 lakh" is twelve point five zero lakh, not rupees and paise
            paise = "" if after in _MULTIPLIERS else amount_of(i + 1)
            said = paise or _number(nxt[0], language, money=True)[0]
            if paise:
                head, _, last = paise.rpartition(" ")
            elif after in _MULTIPLIERS:  # "Rs. 5 lakh": the currency comes after the multiplier
                mult = tokens[i + 2]
                emit(m, said)
                out[-1].resume = b + 1 if text[b : b + 1] == "." else b
                emit(nxt, mult[0])
                emit(mult, w["₹"])
                i += 3
                continue
            else:
                head, last = said, w["rupee"] if _ascii(nxt[0]) == "1" else w["₹"]
            emit(m, head)
            out[-1].resume = b + 1 if text[b : b + 1] == "." else b  # the dot of "Rs." is not said
            emit(nxt, last)
            i += 2
            continue

        if a in found:
            abbr = found[a]
            parts = abbreviations[abbr[0]].split("|")
            for k, part in enumerate(parts):
                t = tokens[i + k]
                out.append(SpokenToken(t.start(), t.end(), part, t.end(), glued=k > 0))
            out[-1].resume = abbr.end()
            i += len(parts)
            continue

        said = m[0]
        phone = next(((x, y) for x, y in phones if x <= a < y or x == a - 1), None)
        if phone and any(c.isdecimal() for c in said) and not any(s in said for s in "₹$%"):
            raw = "".join(c for c in _ascii(said) if c.isdigit())
            plus = text[:a].rstrip().endswith("+")
            sizes = {10: [5, 5], 12: [2, 5, 5]}.get(len(raw))
            said = spoken.digits(raw, language, sizes)
            if plus:
                said = f"{w['plus']} {said}"
        elif m["date"]:
            said = _date(said, language)
        elif m["number"] and _ORDINAL_SUFFIX.match(text, b):
            # "2nd": one word per token cannot spell it, and every voice reads it as written
            emit(m, m[0])
            nxt = tokens[i + 1]
            emit(nxt, nxt[0])
            i += 2
            continue
        elif m["time"] or (
            m["number"]
            and (following(i) in _CLOCK_WORDS or _AMPM.match(text, b))
            and re.fullmatch(r"([01]?\d|2[0-3])\.[0-5]\d", _ascii(said))
        ):
            hour, minute = (int(x) for x in re.split("[:.]", _ascii(said)))
            if hour > 23 or minute > 59:
                said = f"{number_to_words(hour, language)} {number_to_words(minute, language)}"
            else:
                nxt_word = following(i)
                ampm = _AMPM.match(text, b)
                after = f"{ampm[1].lower()}m" if ampm else nxt_word.lower()
                head, last = _time(hour, minute, language, preceding(i), after)
                if nxt_word in _CLOCK_WORDS:
                    nxt = tokens[i + 1]
                    if last == "o'clock" or not head:
                        head, last = head or last, nxt[0]
                    elif lang == "en":
                        head, last = f"{head} {last}", nxt[0]
                    emit(m, head)
                    emit(nxt, last)
                    i += 2
                    continue
                said = f"{head} {last}".strip()
        elif m["number"]:
            glued_before = a > 0 and re.match(f"[{_LATIN}]", text[a - 1])
            glued_after = re.match("[A-Z]", text[b : b + 1])
            raw = _ascii(said)
            if (glued_before or glued_after) and raw.isdigit():  # A4, 5G, MH12AB: a code, said in English
                short = len(raw) <= 2 and not raw.startswith("0")
                said = spoken.cardinal(int(raw), "en-IN") if short else spoken.digits(raw, "en-IN")
            elif preceding(i).lower() in _CODE_WORDS and raw.isdigit() and 3 <= len(raw) <= 8:
                said = spoken.digits(raw, language)
            else:
                money = _money(said, language) if "₹" in said and following(i) not in _MULTIPLIERS else ""
                if money:
                    if following(i) == _nfc(w["₹"]):
                        money = money.replace(f" {w['₹']}", "", 1)
                    emit(m, money)
                    i += 1
                    continue
                said, unit = _number(said, language)
                if unit and following(i) in _MULTIPLIERS:
                    carry = "" if following(i + 1) == _nfc(unit) else f" {unit}"
                    nxt = tokens[i + 1]
                    emit(m, said)
                    emit(nxt, nxt[0] + carry)
                    i += 2
                    continue
                if unit == w["₹"] and _ascii(m[0]).lstrip("₹ ") == "1":
                    unit = w["rupee"]
                if unit and following(i) not in (_nfc(unit), _nfc(w["₹"])):
                    said = f"{said} {unit}"
        emit(m, said)
        i += 1
    return out


def normalize(
    text: str, language: str, style: Literal["v1", "v3"] = "v3", **options: Any
) -> NormalizedText:
    """Expand numbers and abbreviations. Latin words are kept and listed in latin_words.

    style="v3", the default, is natural speech; `options` are the fields of `style_v3.Options`
    (number_system, date_order, clock, repeat). style="v1" is the older reading and takes no options.
    """
    if style == "v3":
        out = _natural_speech(text, language, style_v3.Options(**options))
        return NormalizedText(out, [m[0] for m in TOKEN_RE.finditer(out) if is_latin(m[0])])
    if style != "v1" or options:
        raise ValueError(f"style {style!r} is not known here, or takes no options")
    out, pos = "", 0
    plus = WORDS[spoken.lang_code(language)]["plus"]
    for t in spoken_tokens(text, language):
        gap = "" if t.glued else text[pos : t.char_start]
        if t.text.startswith(f"{plus} ") and gap.rstrip().endswith("+"):
            gap = gap.rstrip()[:-1]
        if not gap and not t.glued and pos:
            # डॉ.शर्मा, and letters joined to digits (A4)
            joined = text[pos - 1].isalnum() and text[t.char_start].isalnum()
            joined = joined and (text[pos - 1].isdecimal() or text[t.char_start].isdecimal())
            # an Indic ending stays attached to its number: दसवीं, पाँचवें, पंचवीसला
            joined = joined and bool(re.search(f"[{_LATIN}]", text[pos - 1] + text[t.char_start]))
            joined = joined and not _ORDINAL_SUFFIX.match(text, t.char_start)  # 2nd
            if text[pos - 1] == "." or joined:
                gap = " "
        out += gap + t.text
        pos = t.resume
    out += text[pos:]
    return NormalizedText(out, [m[0] for m in TOKEN_RE.finditer(out) if is_latin(m[0])])


# ---------------------------------------------------------------- natural speech (style v3)


@dataclass(frozen=True)
class _Value:
    """A value found in the text. `said` is set where the words do not depend on the text around it."""

    start: int
    end: int
    kind: str
    value: str = ""
    said: str = ""
    repeat: bool = False


_INDIC = f"{DEVA}{GUJR}"
_UNITS = "KG|KM|CM|MM|GB|MB|TB|KB|ML|KW|KWH"
_A_TIME = re.compile(r"(?<![\d:.,/₹$])(\d{1,2})(?:([:.])(\d{2}))?(?![\d:/%]|[.,]\d)")
_A_DATE = re.compile(
    r"(?<![\w/.,\-])(?:\d{4}([/.\-])\d{1,2}\1\d{1,2}|\d{1,2}([/.\-])\d{1,2}\2\d{4}|\d{1,2}/\d{1,2}/\d{2})"
    r"(?![\d/\-]|\.\d)"
)
_A_OF_B = re.compile(r"(?<![\w/.,₹$\-])(\d{1,4})/(\d{1,4})(?![A-Za-z\d/]|[.,]\d)")
_PLATE = re.compile(rf"(?<![A-Za-z\d])[A-Z]{{2}}[ -]\d{{1,2}}[ -][A-Z]{{1,3}}[ -]\d{{4}}(?![{_LATIN}\d])")
_A_CODE = re.compile(rf"(?<![{_LATIN}\d/.@_°\-])[A-Z\d]+(?:[-/_.][A-Z\d]+)*(?![{_LATIN}\d@]|[-/_.][a-z])")
# "10KG", "24X7", "COVID-19", "INR500", and A4 or 5G, which everybody says in English.
_NOT_A_CODE = re.compile(
    rf"\d+(?:{_UNITS})(?:-\d+(?:{_UNITS}))?|\d+X\d+|[A-Z]{{4,}}-\d{{1,2}}|(?:INR|USD|RS)\.?\d.*|[A-Z]\d{{1,2}}|\d{{1,2}}[A-Z]"
)
_KEYED = re.compile(
    rf"(?<![{_LATIN}{_INDIC}])(?:otp|pin|cvv|code|password|ओटीपी|पिन|सीवीवी|कोड|ઓટીપી|પિન|કોડ)(?![{_LATIN}{_INDIC}])"
    r"\s*(?:(?:is|no\.?|number|नंबर|क्रमांक|નંબર)\s*){0,2}[:\-]?\s*(\d[\d\-]+\d)(?![\d%/:]|[.,]\d)",
    re.I,
)
_PHONE_334 = re.compile(r"(?<![\d₹$.,/:])(?:\+\s?91[\s-]?)?[6-9]\d{2}[\s-]\d{3}[\s-]\d{4}(?![\d/:]|[.,]\d)")
# Style v3 only: 98765 - 43210, and a 1800 number however its figures are grouped.
_PHONE_GROUPED = re.compile(
    r"(?<![\d₹$.,/:\-])(?:[6-9]\d{4}\s+-\s+\d{5}|18[06]0(?=(?:[\s-]?\d){6,7}(?!\d|[\s-]\d))(?:[\s-]\d+){1,4})"
    r"(?![\d/:]|[.,]\d)"
)
# Digits with hyphens in them are a code after one of these words, or by themselves from three groups up.
_REFERENCE = re.compile(
    rf"(?<![{_LATIN}{_INDIC}])(?:ref|reference|id|account|a/c|acct|pnr|ticket|invoice|order|policy|booking|consumer"
    r"|customer|aadhaar|संदर्भ|रेफ़रेंस|रेफरेंस|आईडी|आयडी|खाता|खाते|टिकट|तिकीट|इनवॉइस|ऑर्डर|पॉलिसी|बुकिंग|आधार"
    r"|સંદર્ભ|આઈડી|ખાતું|ખાતા|ટિકિટ|ઇનવોઇસ|ઓર્ડર|પોલિસી|બુકિંગ|આધાર)"
    r"\s*\.?\s*(?:(?:is|id|no\.?|number|नंबर|क्रमांक|નંબર)\s*){0,2}[:#]?\s*(\d+(?:-\d+)+)(?![\d%/:]|[.,]\d)",
    re.I,
)
_LONG_GROUPS = re.compile(rf"(?<![\w₹$.,/:\-])(\d+(?:-\d+){{2,}})(?![\d%/:{_LATIN}]|[.,]\d|-)")
_DASHES = re.compile(r"(?<=[A-Z\d])[\u2010-\u2015](?=[A-Z\d])")
_A_NUMBER = re.compile(
    rf"(?:(?P<sign>{style_v3.SIGN})\s*(?P<money>\d+(?:,\d+)*(?:\.\d+)?|\.\d+)|(?<![{_LATIN}\d])(?<!\d[.,])"
    rf"(?P<bare>\d+(?:,\d+)*(?:\.\d+)?))(?!\d)",
    re.I,
)
# A bare 3/4 is a date only beside one of these.
_DATE_WORD_BEFORE = re.compile(
    rf"(?<![{_LATIN}{_INDIC}])(?:on|by|dated?|due|before|after|from|till|until|तारीख|दिनांक|તારીખ|દિનાંક)"
    r"\s*:?\s*$",
    re.I,
)
_DATE_WORD_AFTER = re.compile(
    rf"\s*(?:तक|को|तारीख|ला|पर्यंत|रोजी|पूर्वी|तारखेला|तारखेपर्यंत|(?:ના|ની)\s+રોજ|સુધી|તારીખે|તારીખ)(?![{_INDIC}])"
)
_HOUSE_WORD = re.compile(
    r"(?:flat|house|plot|block|no\.?|number|फ्लैट|फ्लॅट|मकान|घर|प्लॉट|नंबर|ફ્લેટ|ઘર|મકાન|પ્લોટ|નંબર)\s*$", re.I
)


def _named_dates(text: str, lang: str) -> list[_Value]:
    """9 January 2027, 9 जनवरी, January 9, 2027 and January 2027."""
    months = ranges.month_words(lang)
    name = "|".join(sorted(map(re.escape, months), key=len, reverse=True))
    end = rf"(?![{_LATIN}{_INDIC}])"
    found = []
    for pattern in (
        rf"(?<![\d/.,:\-])(?P<d>\d{{1,2}})\s+(?P<m>{name}){end}(?:,?\s+(?P<y>\d{{4}})(?!\d|[.,]\d))?",
        rf"(?<![{_LATIN}{_INDIC}])(?P<m>{name})\s+(?P<d>\d{{1,2}}),?\s+(?P<y>\d{{4}})(?!\d|[.,]\d)",
        rf"(?<![{_LATIN}{_INDIC}])(?P<m>{name})(?P<d>),?\s+(?P<y>[12]\d{{3}})(?!\d|[.,]\d)",
    ):
        for m in re.finditer(pattern, text):
            day = int(m["d"] or 0)
            if day <= 31 and (day or not m["d"]):
                value = f"{int(m['y'] or 0):04d}-{months[m['m']]:02d}-{day:02d}"
                found.append(_Value(m.start(), m.end(), "date", value))
    return found


def _times_in(text: str, language: str, options: style_v3.Options) -> list[_Value]:
    found = []
    for m in _A_TIME.finditer(text):
        after = text[m.end() :]
        clock_word = style_v3.CLOCK_AFTER.match(after)
        bent = style_v3.CLOCK_BENT.match(after) or style_v3.CLOCK_OPEN.match(after)
        marked = _AMPM.match(after) or clock_word or bent
        if m[2] != ":" and not marked:  # 9.30 and 9 are times only before AM, PM or बजे
            continue
        hour, minute = int(m[1]), int(m[3] or 0)
        if hour > 23 or minute > 59:
            said = " ".join(style_v3.whole(n, language) for n in (hour, minute))
            found.append(_Value(m.start(), m.end(), "", said=said))
            continue
        ampm = _AMPM.match(after)
        _, eaten = style_v3.time_beside("", after, language)
        part, _, _ = style_v3.part_beside(text[: m.start()], after, language)
        if part is None and eaten:  # "5 बजे शाम को"
            rest = after[clock_word.end() :] if clock_word else after
            part, _, _ = style_v3.part_beside("", rest, language)
        known = style_v3.to_24h(hour, ampm[1] if ampm else None, part)
        if known is None:  # nothing says which half of the day: no part of the day is made up
            value = f"{hour:02d}:{minute:02d}"
            said = style_v3.time_forms(value, language, options, False, after, before=text[: m.start()])[0]
            _, eaten = style_v3.beside("time", value, language, "", "", after)
            found.append(_Value(m.start(), m.end() + eaten, "", said=said))
        else:
            found.append(_Value(m.start(), m.end(), "time", f"{known:02d}:{minute:02d}"))
    return found


def _numbers_in(text: str, lang: str) -> list[_Value]:
    found = []
    for m in _A_NUMBER.finditer(text):
        figures, after = m["money"] or m["bare"], text[m.end() :]
        value, whole = _ascii(figures).replace(",", ""), "." not in figures
        if m["sign"]:
            found.append(_Value(m.start(), m.end(), "amount", value))
        elif _ORDINAL_SUFFIX.match(after) or re.match(rf"(?!(?:{_UNITS})(?![A-Z]))[A-Z]", after):
            continue  # "2nd" and "5G" stay with the older reading
        elif whole and "," not in figures and (len(value) > 9 or (value[0] == "0" and len(value) > 3)):
            found.append(_Value(m.start(), m.end(), "code", value, repeat=True))
        elif whole and value[0] == "0" and len(value) > 1:
            said = " ".join(spoken.TABLES[lang][int(d)] for d in value)
            found.append(_Value(m.start(), m.end(), "", said=said))
        elif style_v3.kind_of("quantity", "", "", after, lang) == "amount":
            found.append(_Value(m.start(), m.end(), "amount", value))
        elif whole and re.match(f"[{_INDIC}]", after) and not style_v3.scale_at(after, lang)[0]:
            continue  # 10वीं, 25ला: the ending joins the plain number
        elif lang != "en" and re.fullmatch(r"1[89]\d\d", value) and "," not in figures and not (
            style_v3.scale_at(after, lang)[0] or style_v3.PERCENT.match(after)
        ):
            found.append(_Value(m.start(), m.end(), "", said=spoken.cardinal(int(value), lang, year=True)))
        else:
            found.append(_Value(m.start(), m.end(), "quantity", value))
    return found


def _find(text: str, language: str, options: style_v3.Options) -> list[_Value]:
    """The values in the text, in order. Where two readings overlap, the earlier rule here wins."""
    lang = spoken.lang_code(language)
    text = _DASHES.sub("-", text)  # "98765–43210"
    found: list[_Value] = []

    def add(v: _Value) -> None:
        if all(v.end <= o.start or v.start >= o.end for o in found):
            found.append(v)

    pairs = ranges.find_ranges(text, language, options.date_order)

    def add_ranges(kinds: tuple[str, ...]) -> None:
        for r in pairs:
            if r.kind in kinds:
                low, high, end = ranges.say(r, text, language, options)
                add(_Value(r.start, end, "", said=f"{low[0]} {ranges.TO[lang]} {high.text}"))

    for m in _PLATE.finditer(text):
        add(_Value(m.start(), m.end(), "code", re.sub("[ -]", "", _ascii(m[0])), repeat=True))
    # "10-12 बजे" before "12 बजे" is taken for a time of its own, "11 AM-2 PM" before "AM-2" is for a code, and
    # "OTP 10-12 बजे" before the OTP is: see `ranges`
    add_ranges(("time", "date", "year", "weekday", "ordinal"))
    for m in _A_CODE.finditer(text):
        value = re.sub(r"[^A-Z\d]", "", _ascii(m[0]))
        if re.search("[A-Z]", value) and re.search(r"\d", value) and not _NOT_A_CODE.fullmatch(m[0]):
            if not _AMPM.fullmatch(re.sub(r"^[\d.:]+", "", m[0])):  # 6PM
                add(_Value(m.start(), m.end(), "code", value, repeat=len(value) > 3))
    for m in _A_DATE.finditer(text):
        if value := style_v3.read_date(m[0], language, options.date_order):
            add(_Value(m.start(), m.end(), "date", value))
        else:
            link = f" {style_v3.BY[lang]} " if "/" in m[0] else " "
            said = link.join(style_v3.whole(int(n), language) for n in re.split("[/.-]", m[0]))
            add(_Value(m.start(), m.end(), "", said=said))
    for pattern in (_PHONE_RE, _PHONE_334, _SERVICE_PHONE_RE, _PHONE_GROUPED):
        for m in pattern.finditer(text):
            digits = "".join(c for c in _ascii(m[0]) if c.isdigit())
            add(_Value(m.start(), m.end(), "phone", digits, repeat=True))
    for pattern in (_KEYED, shorthand.LAST_DIGITS):
        for m in pattern.finditer(text):
            value = re.sub(r"\D", "", _ascii(m[1]))
            counted = style_v3.kind_of("quantity", "", "", text[m.end() :], lang) == "amount"
            if 3 <= len(value) <= 12 and not counted:
                add(_Value(m.start(1), m.end(1), "code", value, repeat=True))
    for v in _times_in(text, language, options):
        add(v)
    for v in _named_dates(text, lang):
        add(v)
    add_ranges(("amount", "quantity"))
    for pattern, least in ((_REFERENCE, 3), (_LONG_GROUPS, 8)):
        for m in pattern.finditer(text):
            value = re.sub(r"\D", "", _ascii(m[1]))
            if len(value) >= least:
                add(_Value(m.start(1), m.end(1), "code", value, repeat=len(value) > 3))
    for m in _A_OF_B.finditer(text):
        before, after = text[: m.start()], text[m.end() :]
        near = _DATE_WORD_BEFORE.search(before) or _DATE_WORD_AFTER.match(after)
        value = style_v3.read_date(m[0], language, options.date_order)
        if near and value and not _HOUSE_WORD.search(before):
            add(_Value(m.start(), m.end(), "date", value))
        else:
            said = f" {style_v3.BY[lang]} ".join(style_v3.whole(int(n), language) for n in (m[1], m[2]))
            add(_Value(m.start(), m.end(), "", said=said))
    for v in _numbers_in(text, lang):
        add(v)
    return sorted(found, key=lambda v: v.start)


def _natural_speech(text: str, language: str, options: style_v3.Options) -> str:
    text = shorthand.expand(text, language)
    values = _find(text, language, options)
    taken = [(v.start, v.end) for v in values]
    repeats: dict[int, list[str]] = {}
    out, pos = "", 0

    def copy(end: int) -> None:
        """The text up to `end`, its abbreviations read out, with what is said again after its sentence."""
        nonlocal out, pos
        for at in sorted(x for x in repeats if pos <= x <= end):
            out += normalize(text[pos:at], language, "v1").text
            for said in repeats.pop(at):
                out += style_v3.again(said, language, out)
            pos = at
        out += normalize(text[pos:end], language, "v1").text
        pos = end

    for i, v in enumerate(values):
        start, end, said = v.start, v.end, v.said
        if not said:
            before = text[pos:start]
            after = text[end : values[i + 1].start if i + 1 < len(values) else None]
            surface = text[start:end]
            try:
                said = style_v3.running(v.kind, v.value, language, surface, before, after, options)
                ahead, behind = style_v3.beside(v.kind, v.value, language, surface, before, after, options)
                start, end = start - ahead, end + behind
            except (ValueError, ArithmeticError):  # too large to say: digit by digit
                said = spoken.digits(_ascii(surface), language)
        copy(start)
        if out and re.match(f"[{_LATIN}{_INDIC}]", out[-1]):
            out += " "
        out += said
        pos = end
        spelled = v.kind in ("phone", "code")
        apart = spelled or spoken.lang_code(language) == "hi"  # ₹500का: Hindi writes का as its own word
        if re.match(f"[{_LATIN}{_INDIC if apart else ''}]", text[end : end + 1]):
            out += " "
        if spelled and v.repeat and options.repeat:
            repeats.setdefault(style_v3.sentence_end(text, v.end, taken), []).append(said)
    copy(len(text))
    return out
