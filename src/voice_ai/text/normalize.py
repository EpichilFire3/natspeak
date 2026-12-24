"""Read numbers, dates, times, money, phone numbers and abbreviations as words, in hi, mr, gu and en.

This module finds the values in running text; spoken.py knows how to say them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from . import spoken
from .spoken import GU, HI, MR, WORDS  # noqa: F401  (the tables are part of this module's interface)
from .tokens import DEVA, TOKEN_RE, is_latin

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


def normalize(text: str, language: str) -> NormalizedText:
    """Expand numbers and abbreviations. Latin words are kept and listed in latin_words."""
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
