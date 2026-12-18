"""Read numbers, dates, times, money and abbreviations as Hindi or Marathi words.

In-house tables. indic-numtowords 1.1.0 (MIT, 2025) covers both languages but gives number words
only; the 0-99 tables here were compared with it and differ in spelling only.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .tokens import DEVA, TOKEN_RE, is_latin

NEEDS_NATIVE_REVIEW = True

HI = """शून्य एक दो तीन चार पाँच छह सात आठ नौ
दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस
तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस
चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास
पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर
सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी
नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे""".split()

MR = """शून्य एक दोन तीन चार पाच सहा सात आठ नऊ
दहा अकरा बारा तेरा चौदा पंधरा सोळा सतरा अठरा एकोणीस
वीस एकवीस बावीस तेवीस चोवीस पंचवीस सव्वीस सत्तावीस अठ्ठावीस एकोणतीस
तीस एकतीस बत्तीस तेहतीस चौतीस पस्तीस छत्तीस सदतीस अडतीस एकोणचाळीस
चाळीस एक्केचाळीस बेचाळीस त्रेचाळीस चव्वेचाळीस पंचेचाळीस सेहेचाळीस सत्तेचाळीस अठ्ठेचाळीस एकोणपन्नास
पन्नास एक्कावन्न बावन्न त्रेपन्न चोपन्न पंचावन्न छप्पन्न सत्तावन्न अठ्ठावन्न एकोणसाठ
साठ एकसष्ट बासष्ट त्रेसष्ट चौसष्ट पासष्ट सहासष्ट सदुसष्ट अडुसष्ट एकोणसत्तर
सत्तर एक्काहत्तर बाहत्तर त्र्याहत्तर चौऱ्याहत्तर पंच्याहत्तर शहात्तर सत्याहत्तर अठ्ठ्याहत्तर एकोणऐंशी
ऐंशी एक्क्याऐंशी ब्याऐंशी त्र्याऐंशी चौऱ्याऐंशी पंच्याऐंशी शहाऐंशी सत्त्याऐंशी अठ्ठ्याऐंशी एकोणनव्वद
नव्वद एक्क्याण्णव ब्याण्णव त्र्याण्णव चौऱ्याण्णव पंच्याण्णव शहाण्णव सत्त्याण्णव अठ्ठ्याण्णव नव्याण्णव""".split()

MONTHS = {
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "mr": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर".split(),
}
WORDS = {
    "hi": {
        "thousand": "हज़ार",
        "lakh": "लाख",
        "crore": "करोड़",
        "point": "दशमलव",
        "%": "प्रतिशत",
        "₹": "रुपये",
        "$": "डॉलर",
    },
    "mr": {
        "thousand": "हजार",
        "lakh": "लाख",
        "crore": "कोटी",
        "point": "पूर्णांक",
        "%": "टक्के",
        "₹": "रुपये",
        "$": "डॉलर",
    },
}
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
}


@dataclass(frozen=True)
class NormalizedText:
    text: str
    latin_words: list[str] = field(default_factory=list)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _lang(language: str) -> str:
    return "mr" if language == "mr-IN" else "hi"


def number_to_words(n: int, language: str, year: bool = False) -> str:
    """Cardinal number in words, in the Indian system. year=True reads 1947 as "nineteen hundred..."."""
    lang = _lang(language)
    table, w = (MR, WORDS["mr"]) if lang == "mr" else (HI, WORDS["hi"])
    if n < 100:
        return table[n]
    parts = []
    if year and 1100 <= n < 2000:
        hundreds, n = divmod(n, 100)
        parts.append(f"{table[hundreds]}शे" if lang == "mr" else f"{table[hundreds]} सौ")
        return " ".join(parts + ([table[n]] if n else []))
    for size, key in ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand")):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{number_to_words(q, language)} {w[key]}")
    hundreds, n = divmod(n, 100)
    if hundreds:
        if lang == "hi":
            parts.append(f"{table[hundreds]} सौ")
        else:
            # NEEDS_NATIVE_REVIEW: शंभर only stands alone; after हजार or लाख it is एकशे.
            parts.append("शंभर" if hundreds == 1 and n == 0 and not parts else f"{table[hundreds]}शे")
    if n:
        parts.append(table[n])
    return " ".join(parts)


def _ascii(s: str) -> str:
    return "".join(str(int(c)) if c.isdigit() else c for c in s)


def _number(token: str, language: str) -> tuple[str, str]:
    """(number in words, unit word or "")."""
    w = WORDS[_lang(language)]
    s = _ascii(token)
    unit = ""
    for sym in "₹$%":
        if sym in s:
            unit, s = w[sym], s.replace(sym, "")
    whole, _, frac = s.strip().partition(".")
    plain = len(whole) == 4 and not unit and not frac
    digits = whole.replace(",", "")
    if len(digits) > 9 or (len(digits) > 1 and digits[0] == "0"):  # phone numbers and codes
        out = " ".join(number_to_words(int(d), language) for d in digits)
    else:
        out = number_to_words(int(digits), language, year=plain)
    if frac:
        out += f" {w['point']} " + " ".join(number_to_words(int(d), language) for d in frac)
    return out, unit


def _date(token: str, language: str) -> str:
    d, mo, y = (int(x) for x in re.split("[/.-]", _ascii(token)))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return " ".join(number_to_words(x, language) for x in (d, mo, y))
    if y < 100:
        y += 2000 if y < 50 else 1900
    month = MONTHS[_lang(language)][mo - 1]
    return f"{number_to_words(d, language)} {month} {number_to_words(y, language, True)}"


def _time(token: str, language: str) -> tuple[str, str]:
    """(reading without its last word, last word)."""
    h, mi = (int(x) for x in _ascii(token).split(":"))
    hour, minute = number_to_words(h, language), number_to_words(mi, language)
    if _lang(language) == "mr":
        return (hour, "वाजता") if mi == 0 else (f"{hour} वाजून {minute}", "मिनिटे")
    return (hour, "बजे") if mi == 0 else (f"{hour} बजकर {minute}", "मिनट")


@dataclass
class SpokenToken:
    """One token of the original text and the words it is read as (never empty)."""

    char_start: int
    char_end: int
    text: str
    resume: int  # where the original text continues: after the dot of an abbreviation
    glued: bool = False  # a later part of an abbreviation: the gap before it is not text


_CLOCK_WORDS = {"बजे", "वाजता"}
_MULTIPLIERS = {_nfc(w) for w in "सौ हज़ार हजार लाख करोड़ अरब कोटी अब्ज".split()}


def spoken_tokens(text: str, language: str) -> list[SpokenToken]:
    """How each token of tokenize_words(text) is read, one entry per token.

    A unit already written after a number is not said twice (10:30 बजे), and a currency goes after
    the multiplier (₹50 करोड़). A token is never left without a word: in "10:30 बजे" the second
    token carries the last word, मिनट.
    """
    abbreviations = ABBREVIATIONS[_lang(language)]
    pattern = "|".join(re.escape(a) for a in sorted(abbreviations, key=len, reverse=True))
    found = {m.start(): m for m in re.finditer(rf"(?<![{DEVA}])(?:{pattern})", text)}
    tokens = list(TOKEN_RE.finditer(text))
    out: list[SpokenToken] = []

    def following(i: int) -> str:
        """The next token if only spaces separate it from token i."""
        if i + 1 < len(tokens) and not text[tokens[i].end() : tokens[i + 1].start()].strip():
            return _nfc(tokens[i + 1][0])
        return ""

    i = 0
    while i < len(tokens):
        m = tokens[i]
        a, b = m.span()
        if a in found:
            abbr = found[a]
            parts = abbreviations[abbr[0]].split("|")
            for k, part in enumerate(parts):
                t = tokens[i + k]
                out.append(SpokenToken(t.start(), t.end(), part, t.end(), glued=k > 0))
            out[-1].resume = abbr.end()
            i += len(parts)
            continue
        said, carry = m[0], ""
        if m["date"]:
            said = _date(said, language)
        elif m["time"]:
            said, last = _time(said, language)
            if following(i) in _CLOCK_WORDS:
                nxt = tokens[i + 1]
                out.append(SpokenToken(a, b, said, b))
                out.append(SpokenToken(nxt.start(), nxt.end(), last, nxt.end()))
                i += 2
                continue
            said = f"{said} {last}"
        elif m["number"]:
            said, unit = _number(said, language)
            if unit and following(i) in _MULTIPLIERS:
                carry = "" if following(i + 1) == _nfc(unit) else f" {unit}"
                nxt = tokens[i + 1]
                out.append(SpokenToken(a, b, said, b))
                out.append(SpokenToken(nxt.start(), nxt.end(), nxt[0] + carry, nxt.end()))
                i += 2
                continue
            if unit and following(i) != _nfc(unit):
                said = f"{said} {unit}"
        out.append(SpokenToken(a, b, said, b))
        i += 1
    return out


def normalize(text: str, language: str) -> NormalizedText:
    """Expand numbers and abbreviations. Latin words are kept and listed in latin_words."""
    out, pos = "", 0
    for t in spoken_tokens(text, language):
        gap = "" if t.glued else text[pos : t.char_start]
        if not gap and not t.glued and pos and text[pos - 1] == ".":
            gap = " "  # डॉ.शर्मा
        out += gap + t.text
        pos = t.resume
    out += text[pos:]
    return NormalizedText(out, [m[0] for m in TOKEN_RE.finditer(out) if is_latin(m[0])])
