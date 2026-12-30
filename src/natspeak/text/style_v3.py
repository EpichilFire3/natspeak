"""Natural speech (style v3): the rules in docs/natural-speech.md.

`forms` says one marked value (the tagged path, used by `adapt.policy`), `running` says it for running text
(the free-text path, `normalize(style="v3")`), and `beside` tells how much of the text around a value its
spoken form already says ("₹" before it, "PM" after it). Both paths read a number in `_read`, so they cannot
differ in the rules. `sentence_end` and `again` place the repeat of a phone or code.

What v3 does differently from v2: half words with सौ, हज़ार, लाख and करोड़ in a quantity and in a whole amount
(`half_whole` is the one rule for both), in English too ("one and a half lakh"), "point" in every language,
the numbers for a time, a spoken "dash", dollars and cents, the repeat, and no English words in another
language's line after a miss.

No native speaker has read the words in this file.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from . import spoken
from .style_v2 import GAP, INNER, MAX_PHONE_GROUP, Form, _runs, _split, half_words, written_parts


@dataclass(frozen=True)
class Options:
    """`number_system` and `date_order` matter in English only for a value the text itself does not settle;
    Hindi, Marathi and Gujarati always count in lakh and crore. `date_order` None is the locale's own.

    `part_of_day`: a marked time is a 24-hour one, so its value says which half of the day it is in. "text" is
    for values that were themselves read from the text: 10:15 found in "10:15 बजे" may be either."""

    number_system: Literal["auto", "lakh", "million"] = "auto"
    date_order: Literal["DMY", "MDY", "YMD"] | None = None
    clock: Literal["numbers", "colloquial"] = "numbers"
    repeat: bool = True
    part_of_day: Literal["value", "text"] = "value"

    def __post_init__(self):
        for name, value, known in (
            ("number_system", self.number_system, ("auto", "lakh", "million")),
            ("date_order", self.date_order, (None, "DMY", "MDY", "YMD")),
            ("clock", self.clock, ("numbers", "colloquial")),
            ("repeat", self.repeat, (True, False)),
            ("part_of_day", self.part_of_day, ("value", "text")),
        ):
            if value not in known:
                raise ValueError(f"{name} is one of {known}, not {value!r}")


DEFAULT = Options()

# ---------------------------------------------------------------- words

POINT = {"hi": "पॉइंट", "mr": "पॉइंट", "gu": "પોઇન્ટ", "en": "point"}
SEPARATORS = {
    "hi": {"-": "डैश", "/": "स्लैश", ".": "डॉट", "_": "अंडरस्कोर"},
    "mr": {"-": "डॅश", "/": "स्लॅश", ".": "डॉट", "_": "अंडरस्कोर"},
    "gu": {"-": "ડેશ", "/": "સ્લેશ", ".": "ડૉટ", "_": "અંડરસ્કોર"},
    "en": {"-": "dash", "/": "slash", ".": "dot", "_": "underscore"},
}
BY = {"hi": "बटा", "mr": "बाय", "gu": "બાય", "en": "by"}  # "3/4" and "Flat 12/3"
LEAD_IN = {"hi": "फिर से", "mr": "पुन्हा एकदा", "gu": "ફરીથી", "en": "I repeat"}
# 0.25, 0.5 and 0.75 with nothing before them.
FRACTIONS = {
    "hi": {"0.25": "पाव", "0.5": "आधा", "0.75": "पौन"},
    "mr": {"0.25": "पाव", "0.5": "अर्धा", "0.75": "पाऊण"},
    "gu": {"0.25": "પા", "0.5": "અડધો", "0.75": "પોણો"},
}
# By number system, the largest first: size and key in spoken.WORDS, or the English word.
MAGNITUDES = {
    "lakh": ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand")),
    "million": ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")),
}
# unit for 1, unit, sub-unit for 1, sub-unit
CURRENCIES = {
    "₹": {
        lang: (w["rupee"], w["₹"], w["paisa"], w["paise"]) for lang, w in spoken.WORDS.items()
    },
    "$": {
        "hi": ("डॉलर", "डॉलर", "सेंट", "सेंट"),
        "mr": ("डॉलर", "डॉलर", "सेंट", "सेंट"),
        "gu": ("ડૉલર", "ડૉલર", "સેન્ટ", "સેન્ટ"),
        "en": ("dollar", "dollars", "cent", "cents"),
    },
}
_SCALE_WORDS = {
    100: "सौ સો hundred",
    1000: "हज़ार हजार હજાર thousand",
    10**5: "लाख લાખ lakhs lakh lacs lac",
    10**6: "मिलियन મિલિયન millions million",
    10**7: "करोड़ करोड कोटी કરોડ crores crore",
    10**9: "अरब अब्ज અબજ बिलियन બિલિયન billions billion",
    10**12: "ट्रिलियन ટ્રિલિયન trillions trillion",
}


def _pattern(words: str) -> str:
    """Any of the words, longest first, however a nukta letter is stored."""
    out = []
    for word in sorted(unicodedata.normalize("NFD", words).split(), key=len, reverse=True):
        word = re.escape(word)
        for letter, one_character in (("ज", "\u095b"), ("ड", "\u095c"), ("फ", "\u095e")):
            word = word.replace(f"{letter}\u093c", f"(?:{one_character}|{letter}\u093c)")
        out.append(word)
    return "(?:" + "|".join(out) + ")"


_LETTER = r"\w\u0900-\u0963\u0a81-\u0ae3"  # letters and vowel signs; Python's \w leaves the signs out
_END = rf"(?![{_LETTER}])"
# Gujarati writes its case endings on the word before: લાખનો, રૂપિયાના, વાગ્યાથી.
GU_ENDING = "(?:ના|ની|નો|નું|નુ|નાં|ને|થી|માં|માંથી|એ|પર|પરથી|વાળા|વાળી|વાળો|વાળું)"
_END_GU = rf"(?=(?:{GU_ENDING}|સુધી)?{_END})"

SCALE = re.compile(rf"\s*(?P<scale>{_pattern(' '.join(_SCALE_WORDS.values()))}){_END_GU}", re.I)
_SIZES = {unicodedata.normalize("NFC", w): n for n, words in _SCALE_WORDS.items() for w in words.split()}
# An ending written on the magnitude: Marathi लाखांचे, लाखाचे, कोटींचे and लाखच; Hindi लाखों and लाखका. Marathi and
# Hindi change the word before it, so the ending is moved to the last word said ("सहा लाख पंचवीस हजार रुपयांचे").
_INDIC = r"[\u0900-\u0963\u0a81-\u0ae3]"
_SCALE_ENDING = {
    "mr": re.compile(
        rf"\s*(?:(?P<scale>लाख|हजार|हज़ार|अब्ज)(?:(?:ां|ा)(?P<case>{_INDIC}+)|(?P<plain>च|ही)|ो"
        rf"|(?P<bare>ला|चा|ची|चे|च्या|ने|साठी|पर्यंत))"  # लाखला, for लाखाला
        rf"|(?P<scale2>कोटी)(?:(?P<plain2>च|ही)|ं?(?P<case2>{_INDIC}+))){_END}"
    ),
    "hi": re.compile(
        rf"\s*(?P<scale>{_pattern('लाख हज़ार हजार करोड़ करोड अरब')})(?P<plural>ों)?"
        rf"(?P<plain>का|की|के|को|से|में|तक|पर|ने|ही|भी|वाला|वाले|वाली)?{_END}"
    ),
    "gu": re.compile(rf"\s*(?P<scale>લાખ|કરોડ|હજાર|અબજ)ો{_END_GU}"),
}
# What a Marathi ending is written on: the singular; the plural adds an anusvara.
_MR_OBLIQUE = {
    "रुपये": "रुपया", "रुपया": "रुपया", "पैसे": "पैशा", "पैसा": "पैशा",
    "लाख": "लाखा", "हजार": "हजारा", "कोटी": "कोटी", "टक्के": "टक्क्या", "टक्का": "टक्क्या",
}  # fmt: skip
_HI_CASE = re.compile(rf"\s+(?:का|की|के|को|से|में|तक|पर|ने|वाला|वाले|वाली){_END}")  # रुपयों का, but "तीन लाख रुपये"
_HI_PLURAL = {"रुपये": "रुपयों", "पैसे": "पैसों"}
# An ending written on the figures of an amount or a percent: Marathi ₹500ला, 7.5%ने. After a space only those
# count that can be nothing else there ("₹500 ही रक्कम" is "this amount").
_MR_SPACED = "ला|चा|ची|चे|चं|ने|साठी|पर्यंत|पासून|मध्ये|पेक्षा|वर"
_MR_UNIT_ENDING = re.compile(
    rf"(?:(?P<case>(?:(?:{_MR_SPACED}|ना|नी|त|तून|तील|हून|वरील|वरून|नंतर|पूर्वी|कडे|मुळे|बद्दल|सह|शिवाय|ऐवजी"
    rf"|इतका|इतकी|इतके|एवढा|एवढी|एवढे|प्रमाणे)(?:च|ही|चा|ची|चे|च्या)?|च्या{_INDIC}*))|(?P<plain>च|ही)"
    rf"|\s+(?P<spaced>(?:{_MR_SPACED}|च्या)(?:च|ही|चा|ची|चे|च्या)?)){_END}"
)
# Before these one rupee is "एक रुपये का", "એક રૂપિયાનો", not रुपया and રૂપિયો.
_OBLIQUE_BEFORE = {
    "hi": re.compile(rf"\s*(?:का|की|के|को|से|में|तक|पर|ने|वाला|वाले|वाली){_END}"),
    "gu": re.compile(
        rf"(?:{GU_ENDING}|સુધી|\s+(?:ના|ની|નો|નું|નાં|ને|થી|માં|પર|સુધી|વાળા|વાળી|વાળો|વાળું)){_END}"
    ),
}
# Any other ending on a magnitude is not understood: the word stays in the text.
SCALE_BENT = re.compile(rf"\s*{_pattern('लाख कोट हज़ार हजार करोड़ લાખ કરોડ હજાર')}{_INDIC}+")


@dataclass(frozen=True)
class _Ending:
    """An ending taken off a magnitude word, and that word as written."""

    written: str = ""
    case: str = ""
    plain: str = ""  # joined to a word as it is: च, ही; in Hindi a word of its own
    plural: bool = False


def scale_at(text: str, lang: str) -> tuple[str, int, int, _Ending]:
    """(magnitude word or words, their size, where they end, the ending on the last one) at the start of
    `text`: "lakh", "lakh crore", "लाखांचे"."""
    words, size, end, ending = [], 1, 0, _Ending()
    while len(words) < 2 and not ending.written:
        m = SCALE.match(text[end:])
        if not m:
            m = _SCALE_ENDING[lang].match(text[end:]) if lang in _SCALE_ENDING else None
            if not m:
                break
            g = m.groupdict()
            ending = _Ending(m[0].strip(), g.get("case") or g.get("case2") or g.get("bare") or "",
                             g.get("plain") or g.get("plain2") or "",
                             bool(g.get("plural") and _HI_CASE.match(text[end + m.end() :])))  # fmt: skip
        word = m["scale"] or m["scale2"]
        words.append(word)
        size *= _SIZES[unicodedata.normalize("NFC", word).lower()]
        end += m.end()
    return " ".join(words), size, end, ending


# ₹1.2 Cr, ₹5L, ₹50k, $3M. Small letters only right after the figures. For money alone: 5L may be litres.
_SHORT_SCALE = re.compile(
    r"(?:\s?(?P<short>Cr|CR|L|K|Mn|M|Bn|B)|(?P<small>cr|l|k|mn|m|bn|b)|\s(?P<cr>cr))(?![A-Za-z\d])"
)
_SHORT_SIZES = {"cr": 10**7, "l": 10**5, "k": 1000, "mn": 10**6, "m": 10**6, "bn": 10**9, "b": 10**9}
_SHORT_KEYS = {10**7: "crore", 10**5: "lakh", 1000: "thousand"}
_SHORT_WORDS = {
    10**6: {"hi": "मिलियन", "mr": "मिलियन", "gu": "મિલિયન", "en": "million"},
    10**9: {"hi": "बिलियन", "mr": "बिलियन", "gu": "બિલિયન", "en": "billion"},
}


def short_scale_at(figures: str, after: str, lang: str) -> tuple[str, int, int, _Ending]:
    """Like `scale_at`, for the short form after the figures of an amount: "Cr" gives "crore"."""
    m = _SHORT_SCALE.match(after)
    # "Rs. 5,000.00 Cr" on a bank statement is a credit
    if not m or re.fullmatch(r"\d[\d,]{3,}\.\d\d", figures):
        return "", 1, 0, _Ending()
    size = _SHORT_SIZES[(m["short"] or m["small"] or m["cr"]).lower()]
    word = spoken.WORDS[lang][_SHORT_KEYS[size]] if size in _SHORT_KEYS else _SHORT_WORDS[size][lang]
    return word, size, m.end(), _Ending()


def _with_ending(said: str, ending: _Ending, lang: str, money: bool) -> str:
    """`said` with the ending on its last word: "... रुपये" and लाखांचे give "... रुपयांचे". `money`: that word
    is a unit, of money or percent."""
    if lang == "hi":
        head, _, last = said.rpartition(" ")
        if ending.plural and money:
            said = f"{head} {_HI_PLURAL.get(last, last)}"
        return f"{said} {ending.plain}".rstrip()
    if lang != "mr" or not ending.written:
        return said
    head, _, last = said.rpartition(" ")
    if ending.case and last in _MR_OBLIQUE:
        if not money and ending.written.startswith(last):  # "सव्वा सहा लाखाचे": as it was written
            last = ending.written
        else:
            case = ending.case
            one = last in ("रुपया", "पैसा", "टक्का") or (not money and case in ("ला", "ने"))
            if not one:  # ला and ने are the endings of one: "पाचशे रुपयांना", "पाचशे रुपयांनी"
                case = "\u0902" + re.sub("^ने", "नी", re.sub("^ला", "ना", case))
            last = _MR_OBLIQUE[last] + case
    else:
        last += ending.case or ending.plain
    return f"{head} {last}".strip()


SIGN = (
    r"(?:₹|(?:US)?\$|(?<![A-Za-z])(?:Rs\.?|INR|USD)(?![A-Za-z])|(?<![\u0900-\u0963])रु\.?(?![\u0900-\u0963])"
    r"|(?<![\u0a81-\u0ae3])રૂ\.?(?![\u0a81-\u0ae3]))"
)
_SIGN_BEFORE = re.compile(rf"(?P<sign>{SIGN})\s*$", re.I)
_SLASH_DASH = re.compile(r"\s*/-(?!\w)")  # ₹500/-
_RUPEE_AFTER = _pattern("रुपये रुपए रुपया रूपये રૂપિયા રૂપિયો rupees rupee rs INR")
_DOLLAR_AFTER = _pattern("डॉलर ડૉલર ડોલર dollars dollar USD")
_COUNTRY = r"(?:(?:U\.?S\.?|American|अमेरिकी|अमेरिकन|અમેરિકન)\s+)?"
CURRENCY_AFTER = re.compile(
    rf"\s*(?:(?:(?P<rupee>{_RUPEE_AFTER})|(?P<dollar>{_COUNTRY}{_DOLLAR_AFTER})){_END_GU}"
    r"|(?:(?P<rupee_sign>₹)|(?P<dollar_sign>\$))(?!\s*\d))",  # 500₹, 500$
    re.I,
)
# "500 रुपयांची", "500 रुपयों का": the text says the currency with an ending of its own.
CURRENCY_BENT = re.compile(
    r"\s*(?:(?P<rupee>रुपय|रुपए|રૂપિય)|(?P<dollar>डॉलर|ડૉલર|ડોલર))[\u0900-\u0963\u0a81-\u0ae3]+"
)
_SUB_UNITS = _pattern("पैसे पैसा પૈસા પૈસો paise paisa सेंट સેન્ટ cents cent")
SUB_UNIT_AFTER = re.compile(rf"\s*{_SUB_UNITS}{_END}", re.I)
# In the marked text itself: "1250 rupees [and 54 paise]", "50 [paise]". A case ending after it stays.
_SUB_UNIT_INSIDE = re.compile(
    rf"\s*,?\s*(?:(?:and|और|आणि|અને)\s+)?(?P<number>\d{{1,2}})?\s*(?:पैशां|पैशा|सेंट|{_SUB_UNITS})", re.I
)
PERCENT = re.compile(rf"\s*(?:%|{_pattern('प्रतिशत फ़ीसदी टक्के ટકા percent')}{_END})", re.I)
NUMBER = r"\d+(?:,\d+)*(?:\.\d+)?|\.\d+"
_FIGURES = re.compile(NUMBER)

# Words for the part of the day that a text may have beside a time: the index into spoken.DAY_PARTS.
_PART_WORDS = {
    "hi": ("सुबह सवेरे", "दोपहर", "शाम", "रात"),
    "mr": ("सकाळी पहाटे", "दुपारी", "संध्याकाळी सायंकाळी", "रात्री"),
    "gu": ("સવારે", "બપોરે", "સાંજે", "રાત્રે"),
}
_HI_PARTS = " ".join(_PART_WORDS["hi"])
_PART_LINKS = {"hi": "(?:को|के|की)", "mr": "(?:च्या)", "gu": "(?:ના|ની|એ)"}
_EN_PART = r"(?:(?P<p0>morning)|(?P<p1>afternoon)|(?P<p2>evening)|(?P<p3>night|tonight))"
_EN_PART_BEFORE = re.compile(rf"\b{_EN_PART}\s*,?\s*(?:(?:at|by|before|after|from|until|till)\s+)?$", re.I)
_EN_PART_AFTER = re.compile(
    r"\s+(?:in\s+the\s+(?:(?P<p0>morning)|(?P<p1>afternoon)|(?P<p2>evening))|at\s+(?P<p3>night))\b", re.I
)
_AMPM_AFTER = re.compile(
    r"\s*(?P<half>[AaPp])\.?\s?[Mm](?![A-Za-z])(?:\.(?=\s+[a-z\u0900-\u0963\u0a81-\u0ae3]))?"
)
CLOCK_AFTER = re.compile(rf"\s*(?:{_pattern('बजे वाजता વાગ્યે વાગે')}{_END}|o['\u2019]clock\b)", re.I)
# Marathi "11:20 वाजता" is "at 11:20": the minutes then take the ending of "at": वीस मिनिटांनी.
_AT_CLOCK = re.compile(r"वाजता(?=\s|$)")
# Hindi "10:15 बजे" is "at 10:15" too, and "बजकर पंद्रह मिनट" needs a पर for it. Not where the text goes on with
# another postposition, or says what the time is: "10:15 बजे तक", "समय 10:15 बजे है", "अभी 10:15 बजे हैं".
_HI_AT = re.compile(r"बजे(?=\s|$)|\bo['\u2019]clock\b")
_HI_NOT_AT = re.compile(
    rf"\s+(?:से|तक|पर|के|का|की|को|में|बाद|पहले|वाला|वाली|वाले|हैं|हुए|रहे|चुके){_END}|\s*[-\u2013]"
)
_HI_THE_TIME = re.compile(
    rf"(?<![{_LETTER}])(?:समय|टाइम|वक़्त|वक्त|अभी)(?:\s+(?:है|अब|अभी|{_pattern(_HI_PARTS)}))*\s*[:\-]?\s*$"
)
# A postposition for "at" that the text puts after a time: "10:15 AM को", "5:30 बजे शाम को", "10:15 AM ला". The
# words for the time say it themselves.
_AT_LINK = {
    "hi": re.compile(rf"\s*को{_END}"), "mr": re.compile(rf"\s*ला{_END}"),
    "gu": re.compile(rf"(?:એ|\s+પર){_END}"),
}  # fmt: skip
# "5:30 वाजेपर्यंत", "5:30 વાગ્યાથી": the clock word has an ending of its own and stays in the text.
CLOCK_BENT = re.compile(r"\s*(?:वाजे|वाज|વાગ્યા)[\u0900-\u0963\u0a81-\u0ae3]+")
# "10:30 વાગ્યા પછી": the clock word by itself, before a word that is not "at".
CLOCK_OPEN = re.compile(rf"\s*વાગ્યા{_END}")

# What a time may be followed by that is not "at": after, before, until, from, of. "મિનિટે" and "वाजता" say
# "at", so the clock word changes its form: "ત્રીસ મિનિટ પછી", "तीस मिनिटांनंतर".
_GU_NOT_AT = re.compile(
    rf"\s*(?:(?:સુધી|વચ્ચે|દરમિયાન|પછી|પહેલાં|પહેલા|બાદ|આસપાસ){_INDIC}*|{GU_ENDING}{_END})"
)
# These are said with the time, so that a marked time has no pause before them: "ત્રીસ મિનિટ પહેલાં, ...".
_GU_WITH = re.compile(rf"\s+(?:પહેલાં|પહેલા|બાદ|સુધીમાં|વચ્ચે|દરમિયાન|આસપાસ){_END}")
_MR_NOT_AT = re.compile(r"\s*(?P<of>च्या\s+)?(?P<word>नंतर|आधी|अगोदर|पूर्वी|पर्यंत|पासून)")
_MR_OF = re.compile(rf"\s*(?P<case>ची|चा|चे|च्या){_END}|(?=\s+(?:दरम्यान|सुमारास){_END})")
_MR_CLOCK = {"नंतर": "वाजल्या", "पासून": "वाजल्या", "पर्यंत": "वाजे"}  # others: वाजण्यापूर्वी, वाजण्याआधी


def gu_bare(said: str) -> str:
    """A Gujarati time without its "at": "વાગ્યા" and "મિનિટ", as other postpositions need."""
    return re.sub("વાગ્યે$", "વાગ્યા", re.sub("મિનિટે$", "મિનિટ", said))


def ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in text)


# ---------------------------------------------------------------- whole numbers


def system_of(figures: str) -> str | None:
    """What the commas say: "3,45,000" is lakh, "345,000" is million, anything else says nothing."""
    first, *rest = figures.partition(".")[0].split(",")
    if not rest or len(rest[-1]) != 3:
        return None
    if len(first) <= 2 and len(rest) > 1 and all(len(g) == 2 for g in rest[:-1]):
        return "lakh"
    if all(len(g) == 3 for g in rest) and len(first) <= 3 and (len(rest) > 1 or len(first) == 3):
        return "million"
    return None


def whole(n: int, language: str, system: str = "lakh") -> str:
    """A cardinal in lakh and crore, or (English only) in million, billion and trillion."""
    if not 0 <= n < 10**16:
        raise ValueError(f"cannot say {n}")
    if system == "million" and spoken.lang_code(language) == "en":
        parts, rest = [], n
        for size, word in MAGNITUDES["million"]:
            count, rest = divmod(rest, size)
            if count:
                parts.append(f"{whole(count, language, system)} {word}")
        if rest or not parts:
            parts.append(("and " if parts and rest < 100 else "") + spoken.cardinal(rest, language))
        return " ".join(parts)
    if n <= spoken.MAX_NUMBER:
        return spoken.cardinal(n, language)
    crores, rest = divmod(n, 10**7)
    tail = spoken.cardinal(10**7 + rest, language).split(" ", 1)[1]  # "one crore ..." without its "one"
    return f"{spoken.cardinal(crores, language)} {tail}"


def point(value: str, language: str, system: str = "lakh") -> str:
    """"7.25" as seven, point, two, five."""
    lang = spoken.lang_code(language)
    n, _, frac = value.partition(".")
    said = whole(int(n or 0), language, system)
    return said + (f" {POINT[lang]} " + " ".join(spoken.TABLES[lang][int(d)] for d in frac) if frac else "")


def _english_half(count: Decimal, magnitude: str = "") -> str | None:
    """1.25 to 98.75 as "one and a half", "seven and a quarter", or None. `magnitude` is the word it counts:
    "four and three quarters", but "four and three quarter lakh".

    Nobody says "one and a half hundred" or "one and a quarter thousand".
    """
    units, magnitude = int(count), magnitude.lower()
    part = str((count - units).normalize())
    if not 1 <= units < 99 or magnitude == "hundred" or (magnitude == "thousand" and part != "0.5"):
        return None
    three = "three quarter" if magnitude else "three quarters"
    words = {"0.5": "a half", "0.25": "a quarter", "0.75": three}.get(part)
    return words and f"{spoken.cardinal(units, 'en-IN')} and {words}"


def half_whole(value: Decimal, language: str, system: str = "lakh") -> str | None:
    """A whole number, of things or of money, that is an exact half or quarter multiple of its largest
    magnitude: "डेढ़ सौ", "ढाई हज़ार", "साढ़े तीन करोड़", or None. A hundred crore and more counts its crores by the
    same rule: "डेढ़ लाख करोड़"."""
    lang = spoken.lang_code(language)
    system = system if lang == "en" else "lakh"
    if value < 1000:
        return _half_hundreds(value / 100, language) if lang != "en" and value >= 100 else None
    size, key = next(m for m in MAGNITUDES[system] if value >= m[0])
    count = value / size
    if key == "crore" and count >= 100 and count == int(count):
        said = half_whole(count, language)
    else:
        said = _english_half(count, key) if lang == "en" else half_words(count, language)
    return said and f"{said} {spoken.WORDS[lang].get(key, key)}"


def _english_quantity(r: _Read) -> str | None:
    """`half_quantity` for English, where a written magnitude stays as it is ("150 lakh" is not a crore)."""
    if r.scale:
        said = _english_half(Decimal(r.before_scale), r.scale)
        return said and f"{said} {r.scale}"
    if r.value != int(r.value):
        return _english_half(r.value, r.next_scale)
    return None if r.next_scale else half_whole(r.value, "en-IN", r.system)


def half_quantity(value: Decimal, language: str) -> str | None:
    """A quantity in half and quarter words, or None: "साढ़े सात", "आधा", "डेढ़ लाख", "ढाई हज़ार"."""
    lang = spoken.lang_code(language)
    if value < 1:
        return FRACTIONS[lang].get(str(value.normalize()))
    return half_words(value, language) if value != int(value) else half_whole(value, language)


def _half_hundreds(count: Decimal, language: str) -> str | None:
    """150 to 875. Marathi and Gujarati join the hundred to its digit: दीडशे, साडेतीनशे, સાડા ત્રણસો."""
    lang = spoken.lang_code(language)
    said, digit = half_words(count, language), int(count) + (count % 1 == Decimal("0.75"))
    if said is None or digit > 9:  # 975 is not "quarter to ten hundred"
        return None
    if lang == "hi":
        return f"{said} {spoken.WORDS['hi']['hundred']}"
    joined = (spoken.MR_HUNDREDS if lang == "mr" else spoken.GU_HUNDREDS)[digit - 1]
    word = spoken.cardinal(digit, language)
    if said.endswith(word):
        return said[: -len(word)] + joined
    return said + spoken.WORDS[lang]["hundred"]  # दीड, अडीच and सव्वा have no digit in them


# ---------------------------------------------------------------- reading a written number


@dataclass(frozen=True)
class _Read:
    value: Decimal
    digits: str  # the value in figures, its decimals as written
    system: str
    currency: str | None = None
    bent: bool = False  # the text after it says the currency, with an ending
    bent_scale: bool = False  # the text after it says the magnitude, with an ending
    scale: str = ""  # the written magnitude word
    next_scale: str = ""  # English: a magnitude word that stays in the text after the figures
    before_scale: str = ""  # the figures before it
    ending: _Ending = _Ending()  # what was written on the magnitude word, or on the figures of an amount
    oblique: bool = False  # a postposition follows: one rupee is then रुपये, not रुपया
    tail: str = ""  # what else the application marked: "%", " kg"
    halves: bool = True  # False before "paise": "150 paise" is money too
    eat_before: int = 0
    eat_after: int = 0


def _plain(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _off_currency(word: re.Match, lang: str) -> _Ending:
    """The ending on a currency word: चे of रुपयांचे. Hindi's रुपयों has none; its का is a word."""
    case = re.sub("^(?:रुपया\u0902?|डॉलर)", "", word[0].strip())
    return _Ending(word[0].strip(), case) if lang == "mr" else _Ending()


def _unit_ending(tail: str, after: str) -> tuple[_Ending, str, int]:
    """(the Marathi ending on a unit, `tail` without it, how much of `after` it takes). It is in `tail`,
    the rest of the marked text, or in the text after that."""
    m = _MR_UNIT_ENDING.match(tail if tail.strip() else after)
    if not m:
        return _Ending(), tail, 0
    ending = _Ending(m[0].strip(), m["case"] or m["spaced"] or "", m["plain"] or "")
    return (ending, tail[m.end() :], 0) if tail.strip() else (ending, tail, m.end())


def _currency_of(word: re.Match) -> str:
    return "$" if word["dollar"] or word["dollar_sign"] else "₹"


def _read(
    kind: str, value: str, language: str, surface: str, before: str, after: str, options: Options
) -> _Read:
    lang = spoken.lang_code(language)
    exact, digits = Decimal(value.replace(",", "")), value.replace(",", "")
    figures = _FIGURES.search(written := ascii_digits(surface))
    written_number = figures[0] if figures else ""
    tail = written[figures.end() :] if figures else ""
    eaten = eat_before = 0
    scale = before_scale = next_scale = ""
    ending = _Ending()
    if figures:
        # The marked text may stop before the magnitude word, or inside it, before its ending.
        words, size, end, found = scale_at(tail + after, lang)
        if not words and kind == "amount":
            words, size, end, found = short_scale_at(written_number, tail + after, lang)
        inside = end <= len(tail)
        number = Decimal(written_number.replace(",", ""))
        if words and exact in (number, number * size):
            scale, before_scale, ending = words, written_number.replace(",", ""), found
            if exact != number * size:
                exact = number * size
                digits = _plain(exact)
            if inside:
                tail = tail[end:]
            elif kind == "quantity" and lang == "en":
                # "3.45 lakh": the word stays in the text
                scale, before_scale, exact, digits = "", "", number, written_number.replace(",", "")
                next_scale = words
            else:
                tail, eaten = "", end - len(tail)

    if kind == "quantity" and not tail.strip() and (sign := re.match(r"\s*%", after[eaten:])):
        tail, eaten = "%", eaten + sign.end()
    if kind == "quantity" and lang == "mr" and not ending.written and (percent := PERCENT.match(tail)):
        ending, rest, more = _unit_ending(tail[percent.end() :], after[eaten:])
        tail, eaten = percent[0] + rest, eaten + more
    currency, bent, bent_scale = None, False, False
    if sign := re.search(SIGN, surface, re.I) or _SIGN_BEFORE.search(before):
        currency = "$" if re.search(r"\$|USD", sign[0], re.I) else "₹"
        if sign.string is before:
            eat_before = len(before) - sign.start()
    inner = CURRENCY_AFTER.match(tail) if tail else None
    if inner:
        currency, tail = currency or _currency_of(inner), tail[inner.end() :]
    if kind == "amount" and (sub := _SUB_UNIT_INSIDE.match(tail)):
        paise = Decimal(sub["number"] or written_number.replace(",", ""))
        if paise == (exact % 1 if sub["number"] else exact) * 100:
            currency = currency or ("$" if re.search("cent|सेंट|સેન્ટ", sub[0], re.I) else "₹")
            tail = tail[sub.end() :]
    if dash := _SLASH_DASH.match(tail):
        currency, tail = currency or "₹", tail[dash.end() :]
    elif not inner and (word := CURRENCY_BENT.match(tail)):  # all of "500 रुपयांचे" is marked
        currency, bent = currency or ("$" if word["dollar"] else "₹"), True
        if exact % 1:
            bent, ending, tail = False, _off_currency(word, lang), tail[word.end() :]
    if not tail.strip():
        if dash := _SLASH_DASH.match(after[eaten:]):
            currency, eaten = currency or "₹", eaten + dash.end()
        if word := CURRENCY_AFTER.match(after[eaten:]):
            currency = currency or _currency_of(word)
            eaten += word.end()
        elif not inner and (word := CURRENCY_BENT.match(after[eaten:])):
            currency, bent = currency or ("$" if word["dollar"] else "₹"), True
            if exact % 1:  # "12.50 रुपयांचे": the ending goes on the paise
                bent, ending, eaten = False, _off_currency(word, lang), eaten + word.end()
        elif not scale and SCALE_BENT.match(after):
            bent = bent_scale = True
    oblique = False
    if kind == "amount" and not bent and not ending.written:
        rest = after[eaten:]
        if lang == "mr":
            ending, tail, more = _unit_ending(tail, rest)
            eaten += more
        elif lang in _OBLIQUE_BEFORE and not tail.strip():
            oblique = bool(_OBLIQUE_BEFORE[lang].match(rest))
    if kind == "amount" and currency is None:
        if other := re.search(r"[€£¥]", surface + before[-2:]):
            raise ValueError(f"no words for {other[0]}")
        currency = "₹"

    system = "lakh"
    if lang == "en":
        system = options.number_system
        if system == "auto":
            system = system_of(written_number)
            if not system and scale:
                system = "million" if "illion" in scale.lower() else "lakh" if scale[0] in "lLcC" else None
            system = system or ("million" if currency == "$" else "lakh")
    if not figures and kind == "amount" and (word := re.search(CURRENCY_AFTER.pattern, surface, re.I)):
        currency = _currency_of(word)
    if not figures and (percent := re.search(PERCENT.pattern + r"\s*$", surface, re.I)):
        tail = percent[0]
    elif not figures:
        tail = ""
    halves = not SUB_UNIT_AFTER.match(after)
    return _Read(
        exact, digits, system, currency, bent, bent_scale, scale, next_scale, before_scale, ending, oblique,
        tail, halves, eat_before, eaten,
    )


def amount_words(units: Decimal, language: str, system: str = "lakh", halves: bool = True) -> str:
    """A whole amount without its unit: "डेढ़ हज़ार", "one crore twenty lakh"."""
    return (half_whole(units, language, system) if halves else None) or whole(int(units), language, system)


def _money(r: _Read, language: str, separated: bool = False, halves: bool = True) -> list[str]:
    """[rupees, paise], or one of them, or a value with three or more decimals said with "point".

    `halves`: "डेढ़ हज़ार रुपये" where there is such a word and no paise; False is standard notation.
    """
    lang = spoken.lang_code(language)
    one, many, sub_one, sub_many = CURRENCIES[r.currency][lang]
    units = int(r.value)
    subs = (r.value - units) * 100
    if subs != int(subs) or r.bent_scale:
        said = point(r.digits, language, r.system)
        return [said if r.bent else _with_ending(f"{said} {many}", r.ending, lang, money=True)]
    out = []
    if units or not subs:
        said = amount_words(Decimal(units), language, r.system, halves and not subs)
        if separated:
            scales = "|".join([*(spoken.WORDS[lang][k] for k in ("crore", "lakh", "thousand")), "million"])
            said = re.sub(rf"(?<!\S)({scales}) (?=\S)", r"\1, ", said)
        unit = one if units == 1 and (subs or not r.oblique) else many
        out.append(said + ("" if r.bent and not subs else f" {unit}"))
    if subs:
        out.append(f"{whole(int(subs), language)} {sub_one if subs == 1 and not r.oblique else sub_many}")
    if not r.bent:
        out[-1] = _with_ending(out[-1], r.ending, lang, money=True)
    if r.tail.strip():
        out[-1] += r.tail
    return out


def _quantity(r: _Read, language: str, halves: bool = True) -> str:
    lang = spoken.lang_code(language)
    said = None
    if halves and r.halves:
        said = _english_quantity(r) if lang == "en" else half_quantity(r.value, language)
    if said is None and r.scale and (lang == "en" or r.value != int(r.value)):
        said = f"{point(r.before_scale, language, r.system)} {r.scale}"
    if said is None:
        said = point(r.digits, language, r.system)
    percent = PERCENT.match(r.tail)
    if not percent:
        return _with_ending(said, r.ending, lang, money=False) + r.tail
    word = "टक्का" if lang == "mr" and r.value == 1 else spoken.WORDS[lang]["%"]
    return _with_ending(f"{said} {word}", r.ending, lang, money=True) + r.tail[percent.end() :]


# ---------------------------------------------------------------- phones and codes


def _dictated(chars: str, language: str, parts: list[tuple[list[int], str]]) -> Form:
    """`parts` are (group sizes, what is said at the end of the part): the long break goes between parts."""
    words = spoken.digits(chars, language, [1] * len(chars)).split(", ")
    text, groups, at = "", [], 0
    for sizes, mark in parts:
        for j, n in enumerate(sizes):
            text += "" if not text else INNER if j else GAP
            group = " ".join(words[at : at + n]) + (f" {mark}" if mark and j == len(sizes) - 1 else "")
            groups.append((len(text), len(text) + len(group)))
            text += group
            at += n
    return Form(text, groups, [n for sizes, _ in parts for n in sizes])


def _smaller(parts: list[tuple[list[int], str]]) -> list[tuple[list[int], str]]:
    return [
        ([k for n in sizes for k in ([n // 2, n - n // 2] if n >= 4 else [n])], mark) for sizes, mark in parts
    ]


def _one_by_one(parts: list[tuple[list[int], str]]) -> list[tuple[list[int], str]]:
    return [([1] * sum(sizes), mark) for sizes, mark in parts]


def phone_groups(digits: str, written: list[str]) -> list[list[int]]:
    """The written groups; with none, 5 and 5 for a mobile, a country code apart, 4-3-3 for 1800 numbers."""
    if len(written) > 1 and all(len(p) == 1 for p in written):
        written = [digits]
    if len(written) > 1 and len(written[-1]) == 1:
        written = [*written[:-2], "".join(written[-2:])]
    if len(written) == 1 and len(digits) == 12 and digits.startswith("91"):
        written = [digits[:2], digits[2:]]
    out: list[list[int]] = []
    for part in written:
        if len(part) >= 9 and part.startswith(("1800", "1860")):
            out += [[4]] + [[n] for n in _split(len(part) - 4, 3)]
        elif len(part) == 10:
            out += [[5], [5]]
        elif len(written) == 1:
            out += [[n] for n in _split(len(part), 3)]
        else:
            out.append(_split(len(part), MAX_PHONE_GROUP))
    return out


def _phone_forms(value: str, language: str, surface: str, before: str) -> list[Form]:
    lang = spoken.lang_code(language)
    digits, written = value, written_parts(surface)
    # "+91 98765 43210" may be marked with the value 9876543210: what is written is said.
    if (as_written := "".join(written)).isdigit() and as_written.endswith(value):
        digits = as_written
    else:
        written = [value]
    parts = [(sizes, "") for sizes in phone_groups(digits, written)]
    out = [_dictated(digits, language, parts), _dictated(digits, language, _smaller(parts))]
    if lang != "en":
        out.append(_dictated(digits, language, _one_by_one(parts)))
    if "+" in surface or before.rstrip().endswith("+"):
        plus = spoken.WORDS[lang]["plus"] + " "
        out = [Form(plus + f.text, [(a + len(plus) * (i > 0), b + len(plus)) for i, (a, b) in
                                    enumerate(f.groups)], f.sizes) for f in out]  # fmt: skip
    return out


def _code_parts(value: str, surface: str, language: str) -> tuple[str, list[tuple[list[int], str]]]:
    """(characters, parts) of a code. A spoken mark ends its part; a space is a break and nothing more."""
    marks = SEPARATORS[spoken.lang_code(language)]
    said = "".join(c for c in ascii_digits(value).upper() if c.isalnum())
    clean = re.sub("[\u2010-\u2015]", "-", ascii_digits(surface or value).upper())
    if "".join(c for c in clean if c.isalnum()) != said:
        clean = said
    pieces = re.findall(r"([^\W_]+)([\W_]*)", clean)
    written: list[tuple[str, str]] = []
    for k, (part, gap) in enumerate(pieces):
        words = list(dict.fromkeys(marks[c] for c in gap if c in marks)) if k + 1 < len(pieces) else []
        written.append((part, " ".join(words)))
    if not any(mark for _, mark in written):
        if len(written) > 1 and all(len(p) == 1 for p, _ in written):  # "A B C"
            written = [(said, "")]
        if len(written) > 1 and len(written[-1][0]) == 1:
            written = [*written[:-2], (written[-2][0] + written[-1][0], "")]
    if len(written) == 1:
        return said, [([n], "") for n in _runs(said)]
    return said, [(_runs(part), mark) for part, mark in written]


def _code_forms(value: str, language: str, surface: str) -> list[Form]:
    said, parts = _code_parts(value, surface, language)
    if not said or sum(n for sizes, _ in parts for n in sizes) != len(said):
        raise ValueError(f"cannot spell {value!r}")
    out = [_dictated(said, language, parts), _dictated(said, language, _smaller(parts))]
    if spoken.lang_code(language) != "en":
        out.append(_dictated(said, language, _one_by_one(parts)))
    return out


# ---------------------------------------------------------------- times


def time_forms(
    value: str, language: str, options: Options = DEFAULT, part: bool = True, after: str = "",
    surface: str = "", before: str = "",
) -> list[str]:
    """`part` False leaves the part of the day out: the text says it, or nothing settles it. A clock word that
    these words replace meant "at", which they then say themselves."""
    lang = spoken.lang_code(language)
    styles = ["plain", "colloquial"] if options.clock == "numbers" else ["colloquial", "plain"]
    if lang != "en":  # the short English form ends in PM, and the part of the day is always a word
        styles.append("short")
    bent = lang != "en" and not CLOCK_AFTER.match(after) and CLOCK_BENT.match(after)
    if bent:
        styles = ["short", "colloquial"] if options.clock == "numbers" else ["colloquial", "short"]
    out = [spoken.clock(value, language, style=s, parts="v3") for s in styles]
    follows = what_follows(value, language, surface, after)
    if bent and not follows:  # "पाच तीस" before "वाजेपर्यंत"
        at, _, minutes = spoken._CLOCK[lang][5:]
        out = [t.removesuffix(f" {at}") for t in out if not t.endswith(minutes)] or out
    ahead, eaten = time_beside(before, after, language)
    linked = lang != "en" and re.search(r"(?:को|ला)$", after[:eaten])
    said, rest = surface + after[:eaten], after[eaten:]
    if follows:
        out = [follows[0](t) for t in out]
    elif lang == "mr" and (linked or _AT_CLOCK.search(said)):
        out = [re.sub("मिनिटे$", "मिनिटांनी", t) for t in out]
    if lang == "hi" and (linked or _HI_AT.search(said)) and not _HI_NOT_AT.match(rest):
        # A time that stands alone, on a card or in a list, is not "at" anything.
        alone = not re.search(rf"[{_LETTER}]", before[: len(before) - ahead] + rest)
        if linked or not (alone or _HI_THE_TIME.search(before)):
            out = [re.sub("मिनट$", "मिनट पर", t) for t in out]
    if not part:
        word = spoken.day_part(int(value[:-3]), language, "v3")
        out = [t.removesuffix(f" {word}") if lang == "en" else t.removeprefix(f"{word} ") for t in out]
    return out


def what_follows(value: str, language: str, surface: str, after: str) -> tuple[Callable, int] | None:
    """(what makes "at 10:30" into the form that the word after it needs, how much of `after` that says), or
    None. That word, or a clock word before it, may be in the marked text: "10:30 વાગ્યા" and " પછી".

    Gujarati leaves the word in the text ("મિનિટ પછી"), and Marathi joins it ("मिनिटांनंतर"). A clock word with
    an ending of its own stays after "दहा तीस", and is replaced where there are only "वाजून सात मिनिटे"."""
    lang, figures = spoken.lang_code(language), re.search(r"\d{1,2}(?:[:.]\d\d)?", ascii_digits(surface))
    if lang not in ("mr", "gu"):
        return None
    tail = surface[figures.end() :] if figures else ""
    text, minute = tail + after, int(value[-2:])
    _, at = time_beside("", text, language, link=False)
    if _AT_LINK[lang].match(text[at:]) and not CLOCK_AFTER.match(text[at:]):
        return None
    rest = text[at:]

    def found(change: Callable, end: int) -> tuple[Callable, int]:
        return change, max(0, at + end - len(tail))

    if (bent := CLOCK_BENT.match(rest)) and not 0 < minute < 10:
        if at >= len(tail):
            return None
        word, clock = bent[0].strip(), spoken._CLOCK[lang]  # it is marked too: "10:30 वाजेपर्यंत"

        def with_word(said: str) -> str:
            said = re.sub(f" {clock[6]} (.*) {clock[7]}$", r" \1", said)
            return f"{said.removesuffix(f' {clock[5]}')} {word}"

        return found(with_word, bent.end())
    if lang == "gu":
        clock_word = re.match(r"\s*વાગ્યા", rest)
        if not (clock_word or _GU_NOT_AT.match(rest)):
            return None
        end = clock_word.end() if clock_word else 0
        if clock_word and (link := _AT_LINK["gu"].match(rest[end:])):  # "વાગ્યા પર" is "at"
            return found(lambda said: said, end + link.end())
        inside = "" if at + end >= len(tail) else tail[at + end :].rstrip()  # "10:07 વાગ્યાથી", all marked
        if not inside and (m := _GU_WITH.match(rest[end:])):
            inside = m[0]
        return found(lambda said: gu_bare(said) + inside, end + len(inside))
    bent = re.match(r"\s*(?:वाजे|वाजल्या|वाजण्या)(?=\S)", rest)
    skip = bent.end() if bent else 0
    if m := _MR_NOT_AT.match(rest[skip:]):
        word = m["word"]

        def joined(said: str) -> str:
            if said.endswith("वाजता"):
                return said.removesuffix("वाजता") + _MR_CLOCK.get(word, "वाजण्या") + word
            return re.sub("मिनिटे$", f"मिनिटां{word}", said)

        return found(joined, skip + m.end())
    if m := _MR_OF.match(rest):
        case = m["case"] or "च्या"
        return found(lambda said: re.sub("मिनिटे$", "मिनिटां", said) + case, m.end())
    return None


def part_beside(before: str, after: str, language: str) -> tuple[int | None, int, int]:
    """(which part of the day the text says beside a time, characters before, characters after it takes)."""
    lang = spoken.lang_code(language)
    if lang == "en":
        for m, eaten in ((_EN_PART_AFTER.match(after), True), (_EN_PART_BEFORE.search(before), False)):
            if m:
                index = next(k for k in range(4) if m[f"p{k}"])
                return index, 0, m.end() if eaten else 0
        return None, 0, 0
    link = rf"(?:\s*{_PART_LINKS[lang]})?"
    for index, words in enumerate(_PART_WORDS[lang]):
        if m := re.search(rf"(?<![{_LETTER}]){_pattern(words)}{link}\s+$", before):
            return index, len(before) - m.start(), 0
    for index, words in enumerate(_PART_WORDS[lang]):  # "5 बजे शाम को"
        if m := re.match(rf"\s+{_pattern(words)}{link}{_END}", after):
            return index, 0, m.end()
    return None, 0, 0


def time_beside(before: str, after: str, language: str, link: bool = True) -> tuple[int, int]:
    """How much of the text before and after a time its words say already. link: with a "को" for "at"."""
    eat_after = 0
    while m := _AMPM_AFTER.match(after[eat_after:]) or CLOCK_AFTER.match(after[eat_after:]):
        eat_after += m.end()
    _, eat_before, more = part_beside(before, after[eat_after:], language)
    eat_after += more
    at = _AT_LINK.get(spoken.lang_code(language)) if link else None
    if at and (m := at.match(after[eat_after:])):
        eat_after += m.end()
    return eat_before, eat_after


def half_is_known(value: str, language: str, surface: str, before: str, after: str) -> bool:
    """Whether the text says which half of the day a time is in. "10:15 बजे" does not. A 24-hour
    figure, AM or PM, a part of the day beside it, or a value that is not what is written does."""
    hour, figures = int(value[:-3]), re.search(r"\d{1,2}", ascii_digits(surface))
    if not surface or hour == 0 or hour > 12 or (figures and int(figures[0]) != hour):
        return True
    parts = _pattern(" ".join(_PART_WORDS.get(spoken.lang_code(language), ())) or "morning")
    if _AMPM_AFTER.search(surface) or re.search(rf"{_EN_PART}|{parts}", surface, re.I):
        return True
    at = 0
    while m := _AMPM_AFTER.match(after[at:]) or CLOCK_AFTER.match(after[at:]):
        if m.re is _AMPM_AFTER:
            return True
        at += m.end()
    return part_beside(before, after[at:], language)[0] is not None


def _part_is_said(before: str, after: str, language: str) -> bool:
    """English only: "tonight at 9:40" keeps its own word."""
    index, _, eaten = part_beside(before, after, language)
    return spoken.lang_code(language) == "en" and index is not None and not eaten


def to_24h(hour: int, half: str | None, part: int | None) -> int | None:
    """The hour of the day from "a" or "p", else from the part of the day; None when nothing settles it."""
    if hour == 0 or hour > 12:
        return hour
    if half:
        return hour % 12 + (12 if half.lower() == "p" else 0)
    if part is None:
        return None
    if part == 3:  # night: 12 to 5 is after midnight
        return hour % 12 if hour % 12 < 6 else hour + 12
    return hour % 12 + (12 if part else 0)


# ---------------------------------------------------------------- dates


def default_order(language: str) -> str:
    return "MDY" if language == "en-US" else "DMY"


def read_date(text: str, language: str, order: str | None = None) -> str | None:
    """The canonical date of 09/01/2027, 2027-01-09, 9.1.27 or a bare 3/4; None when it cannot be one.

    A four-digit first field is the year. Else a field above 12 settles day and month, and only then `order`,
    or the locale's own order, decides.
    """
    fields = re.split(r"[/.\-]", ascii_digits(text).strip())
    if not 2 <= len(fields) <= 3 or not all(f.isdigit() for f in fields):
        return None
    order = order or default_order(language)
    year = None
    if len(fields) == 3:
        if len(fields[0]) == 4:
            year, a, b = fields
            day_first = False
        elif len(fields[2]) == 4:
            a, b, year = fields
            day_first = (order if order != "YMD" else default_order(language)) == "DMY"
        elif order == "YMD":
            year, a, b = fields
            day_first = False
        else:
            a, b, year = fields
            day_first = order == "DMY"
    else:
        a, b = fields
        day_first = order == "DMY"
    first, second = int(a), int(b)
    if first > 12:
        day_first = True
    elif second > 12:
        day_first = False
    day, month = (first, second) if day_first else (second, first)
    if not (1 <= month <= 12 and 1 <= day <= (29 if month == 2 else 30 if month in (4, 6, 9, 11) else 31)):
        return None
    y = 0 if year is None else int(year)
    if year is not None and len(year) == 2:
        y += 2000 if y < 50 else 1900
    return f"{y:04d}-{month:02d}-{day:02d}"


# ---------------------------------------------------------------- one value


def kind_of(kind: str, surface: str, before: str, after: str, language: str) -> str:
    """A quantity with a currency beside it is money: a finder may mark "$1,250.54" as a quantity."""
    if kind != "quantity":
        return kind
    if re.search(SIGN, surface, re.I) or _SIGN_BEFORE.search(before):
        return "amount"
    rest = after[scale_at(after, spoken.lang_code(language))[2] :]
    money = any(p.match(rest) for p in (_SLASH_DASH, CURRENCY_AFTER, CURRENCY_BENT))
    return "amount" if money else kind


def beside(
    kind: str, value: str, language: str, surface: str, before: str, after: str, options: Options = DEFAULT
) -> tuple[int, int]:
    """How many characters just before and just after a value its spoken form already says."""
    kind = kind_of(str(kind), surface, before, after, language)
    if kind == "time":
        ahead, behind = time_beside(before, after, language)
        follows = what_follows(value, language, surface, after)
        return ahead, max(behind, follows[1] if follows else 0)
    if kind == "phone" and "+" not in surface and (m := re.search(r"\+\s*$", before)):
        return len(m[0]), 0
    if kind in ("amount", "quantity"):
        r = _read(kind, value, language, surface, before, after, options)
        return r.eat_before, r.eat_after
    return 0, 0


def ends_in_case(
    kind: str, value: str, language: str, surface: str, before: str, after: str, options: Options = DEFAULT
) -> bool:
    """Whether an amount is said with a case ending that the text has on or after it: "पाचशे रुपयांचे"."""
    if kind_of(str(kind), surface, before, after, language) != "amount":
        return False
    r = _read("amount", value, language, surface, before, after, options)
    return bool(r.ending.case or r.ending.plain or r.tail.strip())


def forms(
    kind: str,
    value: str,
    language: str,
    surface: str = "",
    before: str = "",
    after: str = "",
    options: Options = DEFAULT,
) -> list[Form]:
    """The ways to say a marked value, first choice first, none twice, all in the words of `language`.
    `surface` is the value as written, `before` and `after` the text on either side of it."""
    kind, lang = kind_of(str(kind), surface, before, after, language), spoken.lang_code(language)
    if kind == "phone":
        out = _phone_forms(value, language, surface, before)
    elif kind == "code":
        out = _code_forms(value, language, surface)
    elif kind == "amount":
        r = _read(kind, value, language, surface, before, after, options)
        ways = [_money(r, language), _money(r, language, halves=False),
                _money(r, language, separated=True, halves=False)]  # fmt: skip
        out = []
        for parts in ways:
            link = "and " if lang == "en" else ""
            text = f"{INNER}{link}".join(parts)
            first = len(parts[0])
            spans = [(0, first)] + ([(first + len(INNER), len(text))] if len(parts) > 1 else [])
            out.append(Form(text, spans))
    elif kind == "quantity":
        r = _read(kind, value, language, surface, before, after, options)
        out = [Form(_quantity(r, language), []), Form(_quantity(r, language, halves=False), [])]
    elif kind == "time":
        part = not _part_is_said(before, after, language)
        if options.part_of_day == "text":
            part = part and half_is_known(value, language, surface, before, after)
        out = [Form(t, []) for t in time_forms(value, language, options, part, after, surface, before)]
    else:
        out = [
            Form(t, [m.span() for m in re.finditer(r"[^,\s][^,]*", t)] if kind in ("date", "address") else [])
            for t, _ in spoken.variants(kind, value, language)
        ]
    seen: set[str] = set()
    return [f for f in out if not (f.text in seen or seen.add(f.text))]


def running(
    kind: str, value: str, language: str, surface: str, before: str = "", after: str = "",
    options: Options = DEFAULT,
) -> str:
    """The first form for running text: no line breaks, no commas inside a date or an amount."""
    kind = kind_of(kind, surface, before, after, language)
    if kind == "date":
        return spoken.date(value, language)
    if kind == "amount":
        r = _read(kind, value, language, surface, before, after, options)
        return (" and " if spoken.lang_code(language) == "en" else " ").join(_money(r, language))
    return forms(kind, value, language, surface, before, after, options)[0].text.replace(GAP, INNER)


# ---------------------------------------------------------------- the repeat

_STOPS = re.compile(r"[।॥?!]+[\"'\u201d\u2019)\]]*|\.[\"'\u201d\u2019)\]]*(?=\s|$)|\n")
_NOT_A_STOP = re.compile(
    r"(?:(?<![A-Za-z])(?:Dr|Mr|Mrs|Ms|Prof|Rs|No|St|vs|[A-Z])|डॉ|प्रो|प्रा|रु|सं|क्र|श्री|ડૉ|પ્રો|રૂ|નં|શ્રી)$"
)


def sentence_end(text: str, pos: int, taken: list[tuple[int, int]] | None = None) -> int:
    """Where the sentence that holds `pos` is over, its mark included. A mark inside another value (`taken`)
    or after an abbreviation does not end one."""
    for m in _STOPS.finditer(text, pos):
        if m.start() == pos and m[0] != "\n":
            return m.end()
        if any(a <= m.start() < b for a, b in taken or []):
            continue
        if m[0][0] == ".":
            rest = text[m.end() :].lstrip()
            if rest and _NOT_A_STOP.search(text[: m.start()]):
                continue
            if rest[:1].islower():  # "6:45 p.m. today"
                continue
        return m.start() if m[0] == "\n" else m.end()
    return len(text.rstrip())


def again(said: str, language: str, so_far: str) -> str:
    """The repeat, to go after `so_far`, which ends the sentence (a mark is added where it has none)."""
    lang = spoken.lang_code(language)
    stop = "।" if lang == "hi" else "."
    closed = so_far.rstrip("\"'\u201d\u2019)] ")[-1:] in tuple("।॥?!.")
    return f"{'' if closed else stop} {LEAD_IN[lang]}, {said}{stop}"
