"""Short written forms, put into the longer form that natural speech (style v3) already reads.

₹1.2 Cr -> ₹1.2 crore, 1ला -> पहिला, -₹500 -> minus ₹500, 5-Jan-2026 -> 5 January 2026, and an e-mail address
or UPI id in words. The rules for ranges, endings and half words then apply to them unchanged.
"""

from __future__ import annotations

import re
import unicodedata

from . import ranges, spoken, style_v3

# How "@" is said in India
AT = {"hi": "ऐट द रेट", "mr": "ॲट द रेट", "gu": "ઍટ ધ રેટ", "en": "at the rate"}
MINUS = {"hi": "माइनस", "mr": "मायनस", "gu": "માઇનસ", "en": "minus"}

# The endings that make "first" of a 1, by language and number: what is written after the figure -> the word.
_ORDINALS = {
    "hi": {
        1: "ला पहला ली पहली ले पहले",
        2: "रा दूसरा री दूसरी रे दूसरे",
        3: "रा तीसरा री तीसरी रे तीसरे",
        4: "था चौथा थी चौथी थे चौथे",
        6: "ठा छठा ठी छठी ठे छठे",
    },
    "mr": {
        1: "ला पहिला ली पहिली ले पहिले ल्या पहिल्या",
        2: "रा दुसरा री दुसरी रे दुसरे ऱ्या दुसऱ्या",
        3: "रा तिसरा री तिसरी रे तिसरे ऱ्या तिसऱ्या",
        4: "था चौथा थी चौथी थे चौथे थ्या चौथ्या",
    },
    "gu": {
        1: "લો પહેલો લી પહેલી લું પહેલું લા પહેલા",
        2: "જો બીજો જી બીજી જું બીજું જા બીજા",
        3: "જો ત્રીજો જી ત્રીજી જું ત્રીજું જા ત્રીજા",
        4: "થો ચોથો થી ચોથી થું ચોથું થા ચોથા",
        6: "ઠો છઠ્ઠો ઠી છઠ્ઠી ઠું છઠ્ઠું ઠા છઠ્ઠા ઠ્ઠો છઠ્ઠો ઠ્ઠી છઠ્ઠી ઠ્ઠું છઠ્ઠું ઠ્ઠા છઠ્ઠા",
    },
}


def _ordinal_table(lang: str) -> dict[tuple[int, str], str]:
    out = {}
    for n, pairs in _ORDINALS.get(lang, {}).items():
        words = unicodedata.normalize("NFC", pairs).split()
        for ending, word in zip(words[::2], words[1::2], strict=True):
            # ऱ्या is stored in three ways: one letter, र with a nukta, and र् with a joiner
            for stored in (ending, ending.replace("\u0931", "र\u093c"), ending.replace("\u0931्", "र्\u200d")):
                out[n, stored] = word
    return out


_ORDINAL_WORDS = {lang: _ordinal_table(lang) for lang in _ORDINALS}
_ORDINAL = {
    lang: re.compile(
        rf"(?<![\w₹$.,/:])(?<!\d[-\u2013])(?P<n>\d)"
        rf"(?P<nth>{'|'.join(sorted({e for _, e in table}, key=len, reverse=True))}){style_v3._END_GU}"
    )
    for lang, table in _ORDINAL_WORDS.items()
}
_NETWORK = re.compile(r"\s*(?:નેટવર્ક|ડેટા|સ્પેક્ટ્રમ|સ્પીડ|સિમ|ફોન|સેવા)")  # 3જી is also 3G

# "Card ending 4821", "last 4 digits 4821": digits, not a count. Not "year ending 2026".
LAST_DIGITS = re.compile(
    rf"(?<![{style_v3._LETTER}])(?:(?:card|account|a/c|acct|number|no\.?|mobile|phone|aadhaar)\s[^\d\n]{{0,20}}?"
    r"\bending(?:\s+(?:in|with))?|last\s+(?:4|four)\s+digits(?:\s+(?:are|is))?"
    r"|(?:अंतिम|आखिरी|आख़िरी)\s+(?:4|चार)\s+अंक|शेवटचे\s+(?:4|चार)\s+अंक|છેલ્લા\s+(?:4|ચાર)\s+(?:અંક|આંકડા))"
    r"\s*[:\-]?\s*(\d{3,6})(?![\d%/:]|[.,]\d)",
    re.I,
)
_EMAIL = re.compile(
    r"(?<![A-Za-z\d._%+\-@])(?P<name>[A-Za-z\d](?:[A-Za-z\d._+\-]*[A-Za-z\d])?)"
    r"@(?!(?:Rs|INR|USD)(?![A-Za-z]))(?P<host>[A-Za-z][A-Za-z\d\-]*(?:\.[A-Za-z\d\-]+)*)(?![A-Za-z\d@])"
)
_DATE = re.compile(
    r"(?<![\w/.,:\-])(?P<d>\d{1,2})(?P<sep>[-/.])(?P<m>[A-Za-z]{3,9})(?P=sep)(?P<y>\d{4}|\d{2})(?!\w|[-/.,:]\d)"
)
_SIGN = f"(?i:{style_v3.SIGN})"
# "-₹500" and "₹-500". Not "₹500-₹700" or "₹500 -₹700", which are ranges.
_MINUS_SIGN = re.compile(rf"(?<![^\s(\[:])(?<!\d\s)[-\u2212](?={_SIGN}\s*\d)")
_SIGN_MINUS = re.compile(rf"(?P<sign>{_SIGN}\s*)[-\u2212](?=\d)")
_AMOUNT = re.compile(rf"(?P<sign>{_SIGN}\s*)?(?<![A-Za-z\d.,])(?P<figures>{style_v3.NUMBER})")
_LINK = re.compile(r"\s*[-\u2013]\s*|\s+(?:to|से|ते|થી)\s+|થી\s+")


def _email(m: re.Match, lang: str) -> str:
    names = style_v3.SEPARATORS[lang] | {"+": spoken.WORDS[lang]["plus"], "@": AT[lang]}
    parts = re.findall(r"[A-Za-z]+|\d|[-._+@]", m[0])
    return " ".join(names.get(p) or (spoken.TABLES[lang][int(p)] if p.isdecimal() else p) for p in parts)


def _date(m: re.Match) -> str:
    month = ranges.month_words("en").get(m["m"].capitalize())
    if not month or not 1 <= int(m["d"]) <= 31:
        return m[0]
    year = int(m["y"])
    if len(m["y"]) == 2:
        year += 2000 if year < 50 else 1900
    return f"{int(m['d'])} {spoken.MONTHS['en'][month - 1]} {year}"


def _ordinals(text: str, language: str, lang: str) -> str:
    def say(m: re.Match) -> str:
        before, after = text[: m.start()], text[m.end() :]
        n, nth = int(m["n"]), m["nth"]
        word = _ORDINAL_WORDS[lang].get((n, nth))
        # "दुपारी 1ला या" is "at one", and "₹ 1ला" is money
        if not word or style_v3.part_beside(before, "", language)[0] is not None:
            return m[0]
        if re.search(rf"{_SIGN}\s*$", before):
            return m[0]
        if lang == "gu" and nth == "જી" and _NETWORK.match(after):
            return m[0]
        if lang == "gu" and nth == "થી":  # also "from four": an ordinal only before a date word
            months = "|".join(map(re.escape, [*ranges.month_words(lang), "તારીખ"]))
            if not re.match(rf"\s*(?:{months})", after):
                return m[0]
        return word

    return _ORDINAL[lang].sub(say, text)


def _amounts(text: str, lang: str) -> str:
    """₹5L, ₹5L-10L, ₹5-10L and 5L rupees. Without a currency, "5L" may be litres and stays."""
    found = []  # (match, short form as `short_scale_at` gives it)
    for m in _AMOUNT.finditer(text):
        found.append((m, style_v3.short_scale_at(m["figures"], text[m.end() :], lang)))

    def end(i: int) -> int:
        return found[i][0].end() + found[i][1][2]

    linked = [
        i + 1 < len(found) and bool(_LINK.fullmatch(text[end(i) : found[i + 1][0].start()]))
        for i in range(len(found))
    ]
    money = [
        bool(m["sign"] or style_v3.CURRENCY_AFTER.match(text[end(i) :])) for i, (m, _) in enumerate(found)
    ]
    out, pos = "", 0
    for i, (m, (word, _, taken, _)) in enumerate(found):
        if not word or not (
            money[i] or (i and linked[i - 1] and money[i - 1]) or (linked[i] and money[i + 1])
        ):
            continue
        out += f"{text[pos : m.end()]} {word}"
        pos = m.end() + taken
    return out + text[pos:]


def expand(text: str, language: str) -> str:
    """`text` with its short forms written out. Everything else is left as it is."""
    lang = spoken.lang_code(language)
    text = _EMAIL.sub(lambda m: _email(m, lang), text)
    text = _DATE.sub(_date, text)
    text = _SIGN_MINUS.sub(rf"{MINUS[lang]} \g<sign>", text)
    text = _MINUS_SIGN.sub(f"{MINUS[lang]} ", text)
    text = _amounts(text, lang)
    return _ordinals(text, language, lang) if lang in _ORDINAL else text
