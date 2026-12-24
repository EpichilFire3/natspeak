"""Find critical values in text, and score whether a transcript carries a value.

Recognisers format the same value many ways: digits in any script, number words in any of the four
languages (also English words inside a Hindi sentence), grouped digits, "double seven", spelled
letters. Everything here works on one token stream, so the sentence's language does not matter.
The word lists need a native speaker's check.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from functools import cache, lru_cache

from . import spoken

NEEDS_NATIVE_REVIEW = True
NAME_THRESHOLD = 0.85  # see tests/text/test_entities.py for the pairs that set it


@dataclass(frozen=True)
class Entity:
    kind: str  # a SpanKind value
    value: str  # canonical, as SpanKind defines it
    char_start: int
    char_end: int


@dataclass(frozen=True)
class Match:
    found: bool
    heard: str | None  # the stretch of the transcript that was compared
    score: float  # 0 to 1
    how: str


# ---------------------------------------------------------------- word lists


def _fold(word: str) -> str:
    """Spelling key of a word: no nukta or joiners, one form of nasals, short i and u."""
    w = unicodedata.normalize("NFD", word.casefold())
    for a, b in (("\u093c", ""), ("\u0abc", ""), ("\u200c", ""), ("\u200d", ""), ("\u2019", "'")):
        w = w.replace(a, b)
    w = w.replace("\u0901", "\u0902").replace("\u0a81", "\u0a82")
    w = re.sub("[ङञणनम]\u094d(?=[क-भ])", "\u0902", w)
    w = re.sub("[ઙઞણનમ]\u0acd(?=[ક-ભ])", "\u0a82", w)
    return w.translate(str.maketrans("\u0940\u0942\u0908\u090a\u0ac0\u0ac2\u0a88\u0a8a",
                                     "\u093f\u0941\u0907\u0909\u0abf\u0ac1\u0a87\u0a89"))


# Other spellings of numbers that recognisers and people write.
_NUMBER_VARIANTS = {
    0: "ज़ीरो जीरो ઝીરો શૂન્ય शुन्य सिफ़र",
    1: "वन વન",
    2: "टू ટુ ટૂ",
    3: "थ्री થ્રી",
    4: "फोर फ़ोर ફોર",
    5: "फाइव फ़ाइव ફાઇવ ફાઈવ पांच पाँच પાંચ",
    6: "सिक्स સિક્સ छ छः छे",
    7: "सेवन सेवेन સેવન",
    8: "एट ऐट એઇટ એટ",
    9: "नाइन નાઇન નાઈન",
    10: "टेन ટેન",
    11: "इलेवन ઇલેવન",
    12: "ट्वेल्व ટ્વેલ્વ",
    13: "थर्टीन",
    14: "फोर्टीन",
    15: "फिफ्टीन पन्द्रह ફિફ્ટીન",
    16: "सिक्सटीन",
    17: "सेवेंटीन सतरह",
    18: "एटीन अट्ठारह",
    19: "नाइनटीन उन्निस",
    20: "ट्वेंटी ટ્વેન્ટી",
    25: "पचीस પચીસ",
    26: "छब्बिस",
    30: "थर्टी થર્ટી",
    40: "फोर्टी ફોર્ટી",
    50: "फिफ्टी ફિફ્ટી",
    60: "सिक्सटी",
    70: "सेवेंटी",
    80: "एटी",
    90: "नाइंटी नाइन्टी",
}
# More spellings of the Indic number words.
_INDIC_VARIANTS = {
    28: "अठ्ठाईस अठाईस अट्ठावीस अठावीस અઠાવીસ",
    26: "છવીસ",
    27: "સત્યાવીસ",
    29: "उन्तीस",
    31: "इकत्तीस",
    33: "तेहेतीस तेतीस",
    39: "उन्तालीस ઓગણચાળીસ",
    40: "ચાળીસ",
    41: "એકતાળીસ",
    42: "બેતાળીસ",
    43: "તેતાળીસ",
    44: "चवालीस चव्वालीस ચુમ્માલીસ ચુંમાળીસ ચુમ્માળીસ",
    45: "પિસ્તાળીસ",
    46: "छयालीस शेहेचाळीस છેતાળીસ",
    47: "સુડતાળીસ",
    48: "અડતાળીસ",
    49: "उन्चास",
    53: "तिरेपन",
    54: "चव्वन",
    59: "उन्सठ",
    61: "एकसष्ठ",
    62: "बासष्ठ",
    63: "तिरेसठ त्रेसष्ठ",
    64: "चौसष्ठ",
    65: "पासष्ठ",
    66: "सहासष्ठ",
    67: "सदुसष्ठ",
    68: "अडुसष्ठ",
    69: "उन्हत्तर ઓગણોસિત્તેર ઓગણસિત્તેર ઓગણોતેર",
    75: "पिचहत्तर पछत्तर",
    77: "सतत्तर",
    78: "अठत्तर अठ्याहत्तर",
    79: "उनासी उन्नासी ઓગણએંસી ઓગણ્યાએંસી ઓગણ્યાએંશી ઓગણાએંશી",
    80: "એંશી",
    81: "एक्याऐंशी એક્યાશી",
    82: "બ્યાશી",
    83: "ત્યાશી",
    84: "ચોર્યાશી",
    85: "पंचाऐंशी પંચાશી",
    86: "છ્યાશી",
    87: "सत्याऐंशी સિત્યાશી",
    88: "अठासी अठ्याऐंशी અઠ્યાશી",
    89: "નેવ્યાશી",
    91: "इक्यानबे एक्याण्णव",
    92: "बानबे",
    93: "तिरानबे",
    94: "चौरानबे",
    95: "पंचानबे पंचानवे पचानबे",
    96: "छियानबे",
    97: "सत्तानबे सत्याण्णव",
    98: "अट्ठानबे अठ्ठानवे अठ्याण्णव",
    99: "निन्यानबे નવાણું",
}
_EN_TENS = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
_LETTER_NAMES = {
    "A": "ए એ", "B": "बी બી", "C": "सी સી", "D": "डी ડી", "E": "ई ઈ", "F": "एफ़ એફ", "G": "जी જી",
    "H": "एच એચ", "I": "आई આઈ", "J": "जे જે", "K": "के કે", "L": "एल એલ", "M": "एम એમ", "N": "एन એન",
    "O": "ओ ઓ", "P": "पी પી", "Q": "क्यू ક્યુ", "R": "आर આર", "S": "एस એસ", "T": "टी ટી", "U": "यू યુ",
    "V": "वी વી", "W": "डब्ल्यू ડબલ્યુ", "X": "एक्स એક્સ", "Y": "वाई વાય", "Z": "ज़ेड ઝેડ",
}  # fmt: skip
# Letter names that are also everyday words: usable inside a code, never its evidence on their own.
_SOFT_LETTERS = {_fold(w) for w in "ए ई ओ के जी आई टी सी पी यू जे वी એ ઈ ઓ કે જી આઈ ટી સી પી".split()}
_PLAIN_WORDS = {"otp", "pin", "pnr", "id", "cvv", "sms", "rs", "inr", "am", "pm"}


# English number words as written in Indian scripts are the variants that are not Indic words.
_EN_TENS_ANY = _EN_TENS | set(
    "ट्वेंटी ટ્વેન્ટી थर्टी થર્ટી फोर्टी ફોર્ટી फिफ्टी ફિફ્ટી सिक्सटी सेवेंटी एटी नाइंटी नाइन्टी".split()
)
_EN_UNITS_ANY = set(spoken.EN[1:10]) | set(spoken.EN_ORDINALS[:9]) | set(
    "वन વન टू ટુ ટૂ थ्री થ્રી फोर फ़ोर ફોર फाइव फ़ाइव ફાઇવ ફાઈવ सिक्स સિક્સ सेवन सेवेन સેવન एट ऐट એઇટ એટ "
    "नाइन નાઇન નાઈન".split()
)


def _words(cat: str, val, words: str) -> Iterator[tuple[str, str, object]]:
    for w in words.split():
        yield w, cat, val


@lru_cache
def _lexicon() -> dict[str, tuple[str, object]]:
    entries: list[tuple[str, str, object]] = []
    for table in (spoken.HI, spoken.MR, spoken.GU, spoken.EN[:20]):
        entries += [(w, "unit", n) for n, w in enumerate(table)]
    entries += [(spoken.EN[n], "unit", n) for n in range(20, 100, 10)]
    for n, words in _NUMBER_VARIANTS.items():
        entries += _words("unit", n, words)
    for n, words in _INDIC_VARIANTS.items():
        entries += _words("unit", n, words)
    entries += [("oh", "unit", 0)]
    for i, (a, b) in enumerate(zip(spoken.MR_HUNDREDS, spoken.GU_HUNDREDS, strict=True), 1):
        entries += [(a, "fused", i * 100), (b, "fused", i * 100)]
    entries += _words("fused", 100, "शंभर")
    for n in range(11, 20):  # years: एकोणीसशे, ઓગણીસસો
        entries += [(f"{spoken.MR[n]}शे", "fused", n * 100), (f"{spoken.GU[n]}સો", "fused", n * 100)]
    entries += _words("hundred", 100, "सौ शे સો hundred हंड्रेड હંડ્રેડ")
    entries += _words("scale", 1000, "हज़ार હજાર thousand थाउज़ेंड थाउजंड થાઉઝન્ડ")
    entries += _words("scale", 10**5, "लाख લાખ lakh lakhs lac लैक")
    entries += _words("scale", 10**7, "करोड़ कोटी કરોડ crore crores")
    for n, word in enumerate(spoken.MR_HUNDREDS[1:], 2):  # साडेतीनशे is 350
        entries.append((f"साडे{word}", "fused", n * 100 + 50))
    entries += _words("fused", 150, "दीडशे દોઢસો")
    entries += _words("fused", 250, "अडीचशे અઢીસો")
    entries += _words("frac", Decimal("1.5"), "डेढ़ दीड દોઢ")
    entries += _words("frac", Decimal("2.5"), "ढाई अढ़ाई अडीच અઢી")
    entries += _words("mod", Decimal("0.25"), "सवा सव्वा સવા")
    entries += _words("mod", Decimal("0.5"), "साढ़े साडे સાડા")
    entries += _words("mod", Decimal("-0.25"), "पौने पावणे પોણા પોણો")
    for n, word in enumerate(spoken.MR[1:], 1):  # Marathi writes साडेपाच as one word
        entries.append((f"साडे{word}", "fused_frac", n + Decimal("0.5")))
    entries += _words("repeat", 2, "double डबल ડબલ")
    entries += _words("repeat", 3, "triple ट्रिपल ट्रिप्पल ટ્રિપલ")
    entries += _words("point", None, "point दशमलव पूर्णांक पॉइंट पॉईंट પોઇન્ટ પોઈન્ટ દશાંશ")
    entries += _words("and", None, "and एंड એન્ડ")
    for lang, months in spoken.MONTHS.items():
        entries += [(m, "month", i) for i, m in enumerate(months, 1)]
        if lang == "en":
            entries += [(m[:3], "month", i) for i, m in enumerate(months, 1) if m != "May"]
    for i, words in ((2, "ફેબ્રુઆરી"), (8, "अगस्त ऑगष्ट ઓગસ્ટ ઑગષ્ટ"), (9, "सितम्बर सप्टेंबर sept"),
                     (10, "ऑक्टोबर अक्तूबर ઓક્ટોબર")):
        entries += _words("month", i, words)
    for n, word in enumerate(spoken.EN_ORDINALS, 1):
        if " " not in word:
            entries.append((word, "ordinal", n))
    entries += _words("ordinal", 1, "पहली पहला पहिली पहिला પહેલી પહેલો")
    entries += _words("ordinal", 2, "दूसरी दूसरा दुसरी બીજી")
    entries += _words("ordinal", 3, "तीसरी तीसरा तिसरी ત્રીજી")
    entries += _words("ordinal", 4, "चौथी चौथा ચોથી")
    entries += _words("rupee", None, "रुपये रुपया रुपए रुपयांचे रुपयांची रुपयांचा रु રૂપિયા રૂપિયો રૂ rupees rupee rs inr")
    entries += _words("rupee", None, "रुपीज़ रुपीस रूपीज़ રુપીઝ રૂપીઝ")
    entries += _words("paise", None, "पैसे पैसा પૈસા પૈસો paise paisa")
    entries += _words("percent", None, "प्रतिशत परसेंट फ़ीसदी टक्के टक्का ટકા પર્સન્ટ percent")
    entries += _words("part", 0, "सुबह सवेरे सकाळी સવારે morning")
    entries += _words("part", 1, "दोपहर दुपारी બપોરે afternoon")
    entries += _words("part", 2, "शाम संध्याकाळी સાંજે evening")
    entries += _words("part", 3, "रात रात्री રાત્રે night")
    entries += _words("part", 0, "सकाळ पहाट पहाटे तड़के भोर સવાર પરોઢે")
    entries += _words("part", 1, "दुपार બપોર")
    entries += _words("part", 2, "संध्याकाळ सायंकाळ सायंकाळी सांयकाळी સાંજ")
    entries += _words("part", 3, "रात्र રાત")
    entries += _words("measure", None, "घंटे घंटा सेकंड दिन तास सेकंद दिवस કલાક સેકન્ડ દિવસ hour hours day days "
                      "seconds minute")
    entries += _words("ampm", "am", "am एएम એએમ")
    entries += _words("ampm", "pm", "pm पीएम પીએમ")
    entries += _words("oclock", None, "बजे वाजता વાગ્યે વાગે o'clock")
    entries += _words("past", None, "बजकर वाजून વાગીને")
    entries += _words("minute", None, "मिनट मिनिट मिनिटे मिनिटांनी મિનિટ મિનિટે minutes")
    entries += _words("sep", None, "plus प्लस પ્લસ dash hyphen slash डैश हाइफन स्लैश ડેશ હાઇફન સ્લેશ")
    entries += _words("codeword", None, "otp pin cvv ओटीपी पिन ઓટીપી પિન code कोड કોડ")
    for letter, names in _LETTER_NAMES.items():
        entries += _words("letter", letter, names)

    out: dict[str, tuple[str, object]] = {}
    for word, cat, val in entries:
        key = _fold(word)
        if out.setdefault(key, (cat, val)) != (cat, val):
            raise ValueError(f"word list clash on {word!r}: {out[key]} and {(cat, val)}")
    return out


# Marathi and Gujarati case endings and postpositions that are written onto a word.
_ENDINGS = tuple(
    _fold(e)
    for e in (
        "पर्यंत पासून साठी मध्ये नंतर तील च्या ला ना ने नी ची चे चा चं त "
        "સુધી માટે નાં ના ની નું નો ને થી માં એ \u0ac7"
    ).split()
)
# A short ending on a short stem is usually another word (बारात, સોનું), so numbers need three letters.
_ENDING_CATS = {"month", "scale", "part", "minute", "measure", "rupee", "hundred", "unit", "fused",
                "fused_frac"}  # fmt: skip


def _lookup_stem(word: str, depth: int = 0) -> tuple[str, object] | None:
    """(category, value) of a word that carries a case ending: डिसेंबरला, हजारांची, સવારના."""
    lex = _lexicon()
    for ending in _ENDINGS:
        if len(word) <= len(ending) or not word.endswith(ending):
            continue
        stem = word[: -len(ending)]
        # the oblique form before an ending: हजारां-ची, लाखा-ला
        for base in (stem, stem.removesuffix("\u093e\u0902"), stem.removesuffix("\u093e")):
            got = lex.get(base)
            if not got or got[0] not in _ENDING_CATS:
                continue
            if got[0] in ("unit", "hundred", "fused", "fused_frac") and (len(base) < 3 or ending == "त"):
                continue
            if base != stem and got[0] not in ("scale", "hundred", "minute"):
                continue
            return got
        if not depth and (got := _lookup_stem(stem, 1)):
            return got
    return None


# ---------------------------------------------------------------- tokens and numbers

_TOKEN = re.compile(
    r"(?P<date>(?<!\d)(?:\d{4}([-/.])\d{1,2}\2\d{1,2}|\d{1,2}([-/.])\d{1,2}\3(?:\d{4}|\d{2}))(?!\d))"
    r"|(?P<time>(?<!\d)\d{1,2}:\d{2}(?!\d))"
    r"|(?P<num>\d+(?:,\d+)*(?:\.\d+)?)(?P<suffix>(?:st|nd|rd|th)(?![A-Za-z]))?"
    r"|(?P<ampm>(?<![A-Za-z])[AaPp]\.\s?[Mm](?![A-Za-z])\.?)"
    r"|(?P<word>[\u0900-\u0963\u0970-\u097f\u200c\u200d]+|[\u0a80-\u0ae5\u0af0-\u0aff\u200c\u200d]+"
    r"|[A-Za-z]+(?:['\u2019][A-Za-z]+)*)"
    r"|(?P<sym>[₹%])"
)


@dataclass
class _Token:
    type: str  # date, time, num, word, sym
    text: str
    start: int
    end: int
    cat: str = ""
    val: object = None
    ending: bool = False  # carries a case ending, so a number stops here


@dataclass
class _Item:
    """One token, or a whole number spanning several."""

    cat: str
    val: object
    start: int
    end: int
    chars: str = ""  # what it contributes to a phone number or code
    soft: bool = False
    text: str = ""


def _tokens(text: str) -> list[_Token]:
    lex = _lexicon()
    out = []
    for m in _TOKEN.finditer(text):
        kind = next(k for k in ("date", "time", "num", "ampm", "word", "sym") if m[k] is not None)
        t = _Token(kind, m[0], m.start(), m.end())
        if kind == "num":
            raw = "".join(str(int(c)) if c.isdecimal() else c for c in m["num"] if c != ",")
            t.cat, t.val = "ordinal" if m["suffix"] else "unit", raw
        elif kind == "word":
            got = lex.get(_fold(m[0]))
            if got is None and not m[0].isascii() and (got := _lookup_stem(_fold(m[0]))):
                t.ending = True
            t.cat, t.val = got or ("", None)
        elif kind == "ampm":
            t.type, t.cat, t.val = "word", "ampm", m[0][0].lower() + "m"
        elif kind == "sym":
            t.cat = "rupee" if m[0] == "₹" else "percent"
        out.append(t)
    return out


_SENTENCE = re.compile(r"[।?!\n]|\.(\s|$)")
_JOIN = re.compile(r"[ \t\-]*")


def _is_number_word(t: _Token) -> bool:
    return t.cat in ("unit", "fused", "hundred", "scale", "frac", "mod", "fused_frac")


@lru_cache
def _en_tens() -> frozenset[str]:
    return frozenset(map(_fold, _EN_TENS_ANY))


@lru_cache
def _en_teens() -> frozenset[str]:
    words = [*spoken.EN[10:20], *(w for n in range(10, 20) for w in _NUMBER_VARIANTS[n].split())]
    return frozenset(map(_fold, words))


@lru_cache
def _en_units() -> frozenset[str]:
    return frozenset(map(_fold, _EN_UNITS_ANY))


def _number(text: str, toks: list[_Token], i: int) -> tuple[Decimal, str, int, str] | None:
    """Read one number starting at token i: (value, characters, next index, "unit" or "ordinal")."""
    total, cur, last_scale = Decimal(0), None, None
    after_hundred = tens = False
    kind = "unit"
    j, n = i, len(toks)

    def joined(k: int) -> bool:
        if toks[k - 1].ending:
            return False
        gap = text[toks[k - 1].end : toks[k].start]
        return bool(_JOIN.fullmatch(gap)) or (gap.strip() == "," and toks[k - 1].cat == "scale")

    while j < n and (j == i or joined(j)):
        t = toks[j]
        cat = t.cat
        if cat in ("unit", "ordinal"):
            if t.type == "num":
                try:
                    v = Decimal(t.val)
                except InvalidOperation:
                    break
            else:
                v = Decimal(t.val)
            if cur is None:
                if last_scale is not None and v >= last_scale:
                    break
                cur = v
            elif after_hundred and v < 100 and (t.type != "num" or (v == int(v) and t.val[0] != "0")):
                cur += v
            elif tens and 0 < v < 10 and _fold(t.text) in _en_units():
                cur += v
            else:
                break
            after_hundred = False
            tens = t.type == "word" and _fold(t.text) in _en_tens()
            j += 1
            if cat == "ordinal":
                kind = "ordinal"
                break
            continue
        if cat in ("frac", "fused_frac"):
            if cur is not None:
                break
            cur = t.val
        elif cat == "mod":
            if cur is not None or j + 1 >= n:
                break
            nxt = toks[j + 1]
            if nxt.cat == "unit" and joined(j + 1):
                cur = Decimal(nxt.val) + t.val
                j += 1
            elif nxt.cat in ("hundred", "scale"):
                cur = 1 + t.val
            else:
                break
        elif cat == "hundred":
            if cur is None:
                cur = Decimal(100)
            elif cur < 100 and not after_hundred:
                cur *= 100
            else:
                break
            after_hundred = True
        elif cat == "fused":
            if cur is not None:
                break
            cur, after_hundred = Decimal(t.val), True
        elif cat == "scale":
            if last_scale is not None and t.val >= last_scale:
                break
            total += (1 if cur is None else cur) * t.val
            cur, last_scale, after_hundred = None, t.val, False
        elif cat == "point" and cur is not None and cur == int(cur):
            k, frac = j + 1, ""
            while k < n and toks[k].cat == "unit" and joined(k) and "." not in str(toks[k].val):
                frac += str(toks[k].val)
                k += 1
            if not frac:
                break
            cur += Decimal(f"0.{frac}")
            j, tens = k, False
            continue
        elif cat == "and" and (after_hundred or (total and cur is None)) and j + 1 < n:
            if toks[j + 1].cat not in ("unit", "ordinal"):
                break
        else:
            break
        tens = False
        j += 1
    if j == i:
        return None
    value = total + (cur or 0)
    if j == i + 1 and toks[i].type == "num":
        chars = toks[i].val
    else:
        chars = format(value, "f")
    return value, chars, j, kind


# Words that may stand between an amount and "रुपये" without being part of the number.
_BEFORE_CURRENCY = {
    _fold(w)
    for w in (
        "का के की चा ची चे च्या ના ની નો નું only more indian सिर्फ़ मात्र और आणखी વધુ अधिक जास्त भारतीय"
    ).split()
}


@lru_cache
def _long_number_words() -> dict[bool, tuple[str, ...]]:
    """The spelling keys of the numbers from 11 up, for words in Latin letters (True) and in others."""
    keys = [k for k, (cat, val) in _lexicon().items() if cat == "unit" and val > 10 and len(k) >= 4]
    return {latin: tuple(k for k in keys if k.isascii() is latin) for latin in (True, False)}


# Everyday words that come close to a number word: "within", "new", "progress", "session".
_NOT_NUMBERS = {_fold(w) for w in "અંદર નવું નવુ उन्नति सत्र સત્ર".split()}


@lru_cache(maxsize=4096)
def _like_a_number(word: str) -> bool:
    """True for a word that is nearly a number word: a spelling our lists lack, such as निन्यानवें.

    Both the sound and the letters must be close: भरा ("pay") sounds like बारा but is not written like it.
    """
    key = _fold(word)
    if key in _NOT_NUMBERS:
        return False
    if len(key) > 2 and key.endswith("सौ"):  # छैसौ
        return True
    if key.endswith("ty") and any(SequenceMatcher(None, key, k).ratio() >= 0.8 for k in _EN_TENS):  # fivty
        return True
    return len(key) >= 4 and any(
        SequenceMatcher(None, key, k).ratio() >= 0.7 and name_similarity(key, k) >= 0.75
        for k in _long_number_words()[key.isascii()]
    )


def _cut_short(text: str, toks: list[_Token], j: int) -> bool:
    """True when the number ending before token j is followed by a word we cannot read that is probably the
    rest of the number, so what was read must not count. It is one when it stands between the number and
    the currency or a hundred or thousand, or when it looks like a number word.

    Any other unknown word is taken for ordinary text, so "पाँच हज़ार" and a badly garbled number still
    reads as 5000.
    """
    if j >= len(toks):
        return False
    t = toks[j]
    if t.type != "word" or t.cat or text[toks[j - 1].end : t.start].strip():
        return False
    if toks[j - 1].cat in ("scale", "hundred", "fused") and _like_a_number(t.text):
        return True
    if j + 1 >= len(toks) or toks[j + 1].cat not in ("rupee", "paise", "hundred", "scale"):
        return False
    if j + 2 < len(toks) and toks[j + 2].cat == "unit" and toks[j + 1].text.casefold() in ("₹", "rs", "inr"):
        return False  # "25/12 for Rs 500": the sign belongs to the number after it
    return _fold(t.text) not in _BEFORE_CURRENCY and not text[t.end : toks[j + 1].start].strip()


def _items(text: str, spelled_out: bool = False) -> list[_Item]:
    """spelled_out: the wanted value has letters, so lower and title case words may spell them."""
    toks = _tokens(text)
    out: list[_Item] = []
    i, repeat = 0, None
    broken = -1  # the token at which a number goes on after a word we could not read
    while i < len(toks):
        t = toks[i]
        if t.cat == "repeat":
            repeat = t
            i += 1
            continue
        item = None
        got = _number(text, toks, i) if _is_number_word(t) or t.cat == "ordinal" else None
        if got:
            value, chars, j, kind = got
            item = _Item(kind, value, t.start, toks[j - 1].end, chars if "." not in chars else "")
            if kind == "ordinal" and t.type == "num":
                item.chars = ""  # "2nd EMI" is not the code 2EMI
            item.soft = j == i + 1 and t.text.casefold() == "oh"
            cut = _cut_short(text, toks, j)
            if cut or i == broken:
                item.cat, item.chars = "partial", ""
            if cut:
                broken = j + 1
            i = j
        else:
            item = _Item(t.cat, t.val, t.start, t.end)
            if t.type in ("date", "time"):
                item.cat = t.type
                item.val = t.text
                item.chars = "".join(str(int(c)) for c in t.text if c.isdecimal())
            elif t.cat == "letter":
                item.chars, item.soft = str(t.val), _fold(t.text) in _SOFT_LETTERS
            elif t.type == "word" and t.cat == "" and t.text.isascii() and t.text.isalpha():
                before = text[t.start - 1] if t.start else " "
                after = text[t.end : t.end + 1] or " "
                glued = before.isdecimal() or after.isdecimal()
                spelled = len(t.text) == 1 and t.text not in ("a", "i")
                spelled = spelled or (len(t.text) <= 4 and t.text.isupper())
                loose = spelled_out and len(t.text) <= 3
                if glued or ((spelled or loose) and t.text.lower() not in _PLAIN_WORDS):
                    item.cat, item.chars = "letter", t.text.upper()
                    item.soft = t.text in ("a", "i")  # also an everyday word
            i += 1
        item.text = text[item.start : item.end]
        # "PM62" is part of a code; am and pm only follow a time
        if item.cat == "ampm" and len(item.text) == 2 and item.text.isupper():
            after_time = out and out[-1].cat in ("unit", "time", "oclock", "minute")
            if not after_time or text[item.end : item.end + 1].isdecimal():
                item.cat, item.chars = "letter", item.text
        if repeat is not None:
            if len(item.chars) == 1:
                item.chars *= repeat.val
                item.start = repeat.start
                item.text = text[item.start : item.end]
                if item.cat == "unit":
                    item.val = Decimal(item.chars)
            repeat = None
        out.append(item)
    for k, it in enumerate(out[:-1]):  # "PM sixty two": letters of a code, spelled before its digits
        if it.cat == "ampm" and it.text in ("AM", "PM") and out[k + 1].chars:
            if not _SENTENCE.search(text[it.end : out[k + 1].start]):
                it.cat, it.chars = "letter", it.text
    return out


def _runs(text: str, items: list[_Item]) -> list[list[_Item]]:
    """Stretches of digits and letters with nothing but separators between them."""
    runs: list[list[_Item]] = [[]]
    prev: _Item | None = None
    for k, it in enumerate(items):
        if prev is not None:
            gap = text[prev.end : it.start]
            if _SENTENCE.search(gap) and not (len(prev.chars) == 1 and gap.startswith(".")):
                runs.append([])
        prev = it
        following = items[k + 1].cat if k + 1 < len(items) else ""
        if it.chars and runs[-1]:
            # "4821 पाँच मिनट", "43210, 9 बजे", "4821, 10:30": the later number is something else
            apart = following in ("minute", "oclock", "measure") or it.cat == "time"
            apart = apart or runs[-1][-1].cat == "time"
            # a comma after a complete phone number ends it
            so_far = "".join(i.chars for i in runs[-1])
            comma = "," in text[runs[-1][-1].end : it.start]
            if apart or (comma and so_far.isdigit() and _as_phone(so_far)):
                runs.append([])
        if it.chars:
            runs[-1].append(it)
        elif it.cat != "sep":
            runs.append([])
    return [r for r in runs if r]


def _span_text(text: str, a: _Item, b: _Item) -> str:
    return text[a.start : b.end]


# ---------------------------------------------------------------- amounts, dates, times


@dataclass
class _Found:
    value: object
    start: int
    end: int
    marked: bool = False  # amounts: written as money. times: had a clock cue


def _joined_amount(text: str, items: list[_Item], k: int) -> tuple[int, Decimal]:
    """(first item, value) of an amount written as two or more numbers ending at item k.

    "four fifty" and "twelve thousand four fifty" are the Indian English short form; "12 450" and
    "1 25 000" are digit groups separated by spaces. Only used next to a currency word.
    """
    it = items[k]

    def beside(a: int) -> bool:
        return a >= 0 and items[a].cat == "unit" and not text[items[a].end : items[a + 1].start].strip()

    if re.fullmatch(r"\d{3}", it.text) and beside(k - 1) and re.fullmatch(r"\d{1,2}", items[k - 1].text):
        first, digits = k - 1, items[k - 1].text + it.text
        while beside(first - 1) and re.fullmatch(r"\d{1,2}", items[first - 1].text):
            first -= 1
            digits = items[first].text + digits
        return first, Decimal(digits)
    words = not any(c.isdigit() for c in it.text + (items[k - 1].text if k else ""))
    if words and beside(k - 1) and it.val == int(it.val) and 10 <= it.val <= 99:
        before = items[k - 1].val
        hundreds = before % 1000
        english = _fold(it.text.replace("-", " ").split()[0]) in _en_tens() | _en_teens()
        if english and hundreds == int(hundreds) and 1 <= hundreds <= 9:
            return k - 1, before - hundreds + hundreds * 100 + it.val
    return k, it.val


def _amounts(text: str, items: list[_Item]) -> list[_Found]:
    out: list[_Found] = []
    used: set[int] = set()

    def cat(k: int) -> str:
        return items[k].cat if 0 <= k < len(items) else ""

    for k, it in enumerate(items):
        if it.cat != "unit" or k in used:
            continue
        value, start, end, marked = it.val, it.start, it.end, False
        first, nxt = k, k + 1
        if cat(nxt) == "rupee" or cat(k - 1) == "rupee" or cat(k - 2) == "rupee":
            first, value = _joined_amount(text, items, k)
            if first < k:
                start = items[first].start
                out[:] = [f for f in out if f.start < start]
        if cat(nxt) in ("rupee", "paise") and len(it.chars) == 1 and first == k:
            # "तीन तीन छह तीन रुपये": an amount confirmed digit by digit
            while (
                first
                and cat(first - 1) == "unit"
                and len(items[first - 1].chars) == 1
                and not text[items[first - 1].end : items[first].start].strip()
            ):
                first -= 1
            if first < k and cat(nxt) == "rupee":
                value = Decimal("".join(i.chars for i in items[first : k + 1]))
                start = items[first].start
                out[:] = [f for f in out if f.start < start]
        if cat(first - 1) == "rupee":
            start, marked = items[first - 1].start, True
        if cat(nxt) == "rupee":
            end, marked, nxt = items[nxt].end, True, nxt + 1
        if cat(k + 1) == "paise":
            value, end, marked = it.val / 100, items[k + 1].end, True
        elif marked:
            p = nxt + 1 if cat(nxt) == "and" else nxt
            if cat(p) == "unit" and cat(p + 1) == "paise" and items[p].val < 100:
                value, end = value + items[p].val / 100, items[p + 1].end
                used.add(p)
        out.append(_Found(value, start, end, marked))
    return out


_FILLERS = {
    _fold(w)
    for w in "of the तारीख तारिख तारखेला तारखेस ला को रोजी वीं वी वा मी तारीखे તારીખ તારીખે મી".split()
}


def _near(items: list[_Item], k: int, step: int) -> int:
    """Index of the next item from k in direction step, over date filler words."""
    k += step
    while 0 <= k < len(items) and items[k].cat not in ("unit", "ordinal", "month") and _fold(
        items[k].text
    ) in _FILLERS:
        k += step
    return k


def _year_at(text: str, items: list[_Item], k: int) -> tuple[int, int] | None:
    """(year, index of its last item) if a year starts at item k."""
    if not 0 <= k < len(items) or items[k].cat != "unit":
        return None
    v = items[k].val
    if v != int(v):
        return None
    if 1900 <= v <= 2199:
        return int(v), k
    if v in (19, 20) and k + 1 < len(items) and items[k + 1].cat == "unit":
        low, last = items[k + 1].val, k + 1
        if low == 0 and k + 2 < len(items) and items[k + 2].cat == "unit" and items[k + 2].val < 10:
            low, last = items[k + 2].val, k + 2
        if low < 100 and (low >= 10 or last == k + 2):
            return int(v) * 100 + int(low), last
    return None


def _word_set(words: str) -> frozenset[str]:
    return frozenset(map(_fold, words.split()))


# What साढ़े पाँच or 5/12 counts or measures can be almost any noun, so a time or a date that is not marked as
# one is read only before a word that can follow a moment. Any other word means it is a quantity.
_AFTER_MOMENT = _word_set(
    "तक पर को है हैं होगा होगी होंगे ला पर्यंत नंतर पूर्वी आहे होईल येईल "
    "સુધી પછી પહેલાં પહેલા છે થશે આવશે at by before after please"
)
_LINKS = _word_set("के से च्या ના થી")  # these need one of the next words after them
_AFTER_LINK = _word_set("पहले बाद आसपास करीब शुरू नंतर आधी पूर्वी सुमारास પહેલાં પહેલા પછી આસપાસ રોજ")
_MOMENT_ENDINGS = tuple(_word_set("ला पर्यंत नंतर સુધી \u0ac7"))  # साडेपाचला
_COUNTED = {"unit", "partial", "ordinal", "hundred", "scale", "rupee", "paise", "percent", "measure",
            "minute"}  # fmt: skip

_DATE_AFTER = _word_set("को ला तारीख तारिख तारखेला तारखेस रोजी તારીખ તારીખે રોજ")
_DATE_BEFORE = _word_set("on date dated due दिनांक तारीख तारिख દિનાંક તારીખ")
_DEADLINE_BEFORE = _word_set("by before after from till until")
_OF_DATE = _word_set("का की चा ची चे નો ની નું")
_HOUSE_BEFORE = _word_set("flat house plot block no number फ्लैट फ्लॅट मकान घर प्लॉट नंबर ફ્લેટ ઘર પ્લોટ નંબર")


def _after_moment(text: str, items: list[_Item], k: int) -> str:
    """What comes after item k: the "end" of the clause, a "word" that can follow a time or a date, or ""."""
    if k + 1 >= len(items):
        return "end"
    gap, nxt = text[items[k].end : items[k + 1].start], items[k + 1]
    if _SENTENCE.search(gap):
        return "end"
    if gap.strip():  # "ढाई, तीन महीने" goes on; "ढाई-तीन" does too
        return "end" if gap.strip() in (",", ";", ":") and nxt.cat not in _COUNTED else ""
    word = _fold(nxt.text)
    linked = word in _LINKS and k + 2 < len(items) and _fold(items[k + 2].text) in _AFTER_LINK
    return "word" if linked or word in _AFTER_MOMENT or nxt.cat == "part" else ""


def _is_short_date(text: str, items: list[_Item], k: int, day: int, month: int) -> bool:
    """True when "5/12" at items k and k + 1 is a date, not a fraction, a score or a house number."""
    before = _fold(items[k - 1].text) if k else ""
    after = [_fold(it.text) for it in items[k + 2 : k + 4]]
    follows = _after_moment(text, items, k + 1)
    if after and not text[items[k + 1].end : items[k + 2].start].strip():
        if after[0] in _DATE_AFTER or (after[0] in _LINKS and after[-1] in _DATE_AFTER):
            return True
    if before in _DATE_BEFORE and (follows or day > 12):
        return True
    if day <= month <= 10:  # 1/2, 3/4, 9/10
        return False
    if before in _DEADLINE_BEFORE and (follows or day > 12):
        return True
    return follows == "word" or (follows == "end" and day > 12 and before not in _HOUSE_BEFORE)


def _is_full_date(text: str, items: list[_Item], first: int, last: int) -> bool:
    """True when the day, month and year at items first to last are not "two, three 2000 rupee notes"."""
    nxt = items[last + 1] if last + 1 < len(items) else None
    if first and items[first - 1].cat == "rupee":
        return False
    if items[first].val > 12 and items[last].val % 100:
        return not nxt or nxt.cat not in _COUNTED or bool(_after_moment(text, items, last))
    if nxt and _fold(nxt.text) in _OF_DATE | _DATE_AFTER:
        return True
    return bool(_after_moment(text, items, last))


def _bare_dates(text: str, items: list[_Item]) -> list[_Found]:
    """Dates without a month name: "25/12", and "25 12 2026" in digits or words. Day first.

    The numbers must stand alone: "4 25 12 2026" and "1/25/12" are something else.
    """
    out = []

    def small(k: int, high: int) -> int | None:
        if 0 <= k < len(items) and items[k].cat == "unit" and 1 <= items[k].val <= high:
            return int(items[k].val) if items[k].val == int(items[k].val) else None
        return None

    def gap(k: int) -> str:
        return text[items[k - 1].end : items[k].start].strip()

    def alone(first: int, last: int) -> bool:
        before = first > 0 and items[first - 1].chars and gap(first) in ("", "/", "-", ",")
        after = last + 1 < len(items) and items[last + 1].chars and gap(last + 1) in ("", "/", "-")
        return not before and not after

    for k in range(len(items) - 1):
        day, month = small(k, 31), small(k + 1, 12)
        if day is None or month is None or gap(k + 1) not in ("", "/", "-", ","):
            continue
        got = _year_at(text, items, k + 2)
        if got and gap(k + 2) in ("", "/", "-", ",") and alone(k, got[1]):
            if _is_full_date(text, items, k, got[1]):
                out.append(_Found((got[0], month, day), items[k].start, items[got[1]].end, True))
        elif gap(k + 1) == "/" and alone(k, k + 1) and (day, month) != (24, 7):  # "24/7" is not a date
            if _is_short_date(text, items, k, day, month):
                out.append(_Found((0, month, day), items[k].start, items[k + 1].end, True))
    return out


def _dates(text: str, items: list[_Item], loose: bool = False) -> list[_Found]:
    """Values are (year, month, day); 0 where not said. loose: a date may lack a month name."""
    out = _bare_dates(text, items) if loose else []
    for k, it in enumerate(items):
        if it.cat == "date":
            a, b, c = (int(x) for x in re.split(r"[-/.]", it.val))
            d, m, y = (c, b, a) if a > 999 else (a, b, c)
            if y < 100:
                y += 2000 if y < 50 else 1900
            if 1 <= m <= 12 and 1 <= d <= 31:
                out.append(_Found((y, m, d), it.start, it.end, True))
        if it.cat != "month":
            continue
        day, year, start, end = 0, 0, it.start, it.end

        def day_at(j: int) -> int:
            if 0 <= j < len(items) and items[j].cat in ("unit", "ordinal"):
                v = items[j].val
                if v == int(v) and 1 <= v <= 31:
                    return int(v)
            return 0

        before, after = _near(items, k, -1), _near(items, k, 1)
        last = k
        if day_at(before):
            day, start = day_at(before), items[before].start
        elif day_at(after) and not _year_at(text, items, after):
            day, end, last = day_at(after), items[after].end, after
        got = _year_at(text, items, _near(items, last, 1))
        if got:
            year, end = got[0], items[got[1]].end
        out.append(_Found((year, it.val, day), start, end, True))
    return out


def _resolve(hour: int, part: int | None, ampm: str | None) -> int:
    """24-hour hour from a 12-hour one and a part of the day (0 morning .. 3 night)."""
    if hour >= 13 or hour == 0:
        return hour
    if ampm:
        return hour % 12 + (12 if ampm == "pm" else 0)
    if part == 0:
        return hour % 12
    if part == 1:
        return 12 if hour == 12 else hour + 12 if hour <= 7 else hour
    if part == 2:
        return hour % 12 + 12
    if part == 3:
        return 0 if hour == 12 else hour if hour <= 3 else hour + 12
    return hour


_PART_SKIP = {"in", "the", "at", "को"}

def _said_as_fraction(it: _Item) -> bool:
    """साढ़े पाँच, सवा दो, डेढ़: how clock times are said. "5.5" is not."""
    word = _TOKEN.match(it.text)
    entry = (_lexicon().get(_fold(word[0])) or _lookup_stem(_fold(word[0]))) if word else None
    return bool(entry) and entry[0] in ("mod", "frac", "fused_frac")


def _fraction_is_time(text: str, items: list[_Item], k: int) -> bool:
    """True when साढ़े पाँच without a clock word is a time, not a quantity (साढ़े पाँच बीघा, ढाई-तीन)."""
    if not _said_as_fraction(items[k]):
        return False
    if k and items[k - 1].cat in _COUNTED and not text[items[k - 1].end : items[k].start].strip(" -"):
        return False
    word = _fold(re.split(r"[\s\-]+", items[k].text)[-1])
    if word in _lexicon():
        return bool(_after_moment(text, items, k))
    linked = word.endswith(_fold("च्या")) and k + 1 < len(items) and _fold(items[k + 1].text) in _AFTER_LINK
    return linked or word.endswith(_MOMENT_ENDINGS)


def _times(text: str, items: list[_Item], loose: bool = False) -> list[_Found]:
    """Values are (hour 0-23, minute, whether am or pm is known). loose: any "H M" pair counts."""
    out: list[_Found] = []
    n = len(items)

    def cat(k: int) -> str:
        return items[k].cat if 0 <= k < n else ""

    def word(k: int) -> str:
        return items[k].text.casefold() if 0 <= k < n else ""

    def whole(k: int, low: int, high: int) -> int | None:
        if cat(k) == "unit" and items[k].val == int(items[k].val) and low <= items[k].val <= high:
            return int(items[k].val)
        return None

    def gap(k: int) -> str:
        return text[items[k - 1].end : items[k].start].strip()

    k = 0
    while k < n:
        it = items[k]
        hour = minute = None
        first, last, cue = k, k, False
        if it.cat == "time" or (it.cat == "unit" and re.fullmatch(r"\d{1,2}\.\d{2}", it.text)
                                and cat(k + 1) in ("oclock", "ampm")):
            h, m = (int(x) for x in re.split("[:.]", it.text))
            if h < 24 and m < 60:
                hour, minute, cue = h, m, True
        elif word(k) in ("half", "quarter") and word(k + 1) in ("past", "to"):
            h = whole(k + 2, 1, 12)
            if h is not None:
                if word(k + 1) == "past":
                    hour, minute = h, 30 if word(k) == "half" else 15
                else:
                    hour, minute = (h - 2) % 12 + 1, 45
                last, cue = k + 2, True
        elif it.cat == "unit" and it.val < 24:
            if it.val != int(it.val):  # साढ़े पाँच बजे
                clock = cat(k + 1) == "oclock"
                if clock or _fraction_is_time(text, items, k):
                    hour = int(it.val) or 12
                    minute, last, cue = int((it.val % 1) * 60), k + clock, clock or loose
            elif cat(k + 1) == "past" and whole(k + 2, 0, 59) is not None:
                hour, minute, last, cue = int(it.val), whole(k + 2, 0, 59), k + 2, True
            elif cat(k + 1) == "oclock":
                hour, minute, last, cue = int(it.val), 0, k + 1, True
                # "बारह बजे पचपन मिनट": the minutes after the clock word, unless they count from that hour
                m = whole(k + 2, 0, 59)
                if m is not None and cat(k + 3) == "minute" and not gap(k + 2) and not gap(k + 3):
                    if k + 4 >= n or _fold(items[k + 4].text) not in _AFTER_LINK:
                        minute, last = m, k + 3
            else:
                m = whole(k + 1, 0, 59)
                if m is not None and m < 10:
                    # "five oh five": the zero is said
                    if m == 0 and whole(k + 2, 1, 9) is not None:
                        m, last = whole(k + 2, 1, 9), k + 2
                    else:
                        m = None
                elif m is not None:
                    last = k + 1
                if m is not None and not gap(k + 1):
                    hour, minute = int(it.val), m
                    cue = loose or word(k - 1) in ("at", "by", "before", "after", "from")
                    cue = cue or cat(last + 1) in ("oclock", "ampm")
                else:
                    hour, minute, last = int(it.val), 0, k
                    cue = cat(k + 1) == "ampm"
        if hour is None:
            k += 1
            continue
        if cat(last + 1) == "oclock":
            last += 1
        if cat(last + 1) == "minute":
            last += 1
        ampm = part = None
        start, end = items[first].start, items[last].end
        if cat(last + 1) == "ampm":
            ampm, end, cue = items[last + 1].val, items[last + 1].end, True
        else:
            for j in range(first - 1, max(first - 4, -1), -1):
                if cat(j) == "part":
                    part, start = items[j].val, items[j].start
                    break
                if cat(j) in ("unit", "oclock", "time"):
                    break
            if part is None:
                for j in range(last + 1, min(last + 5, n)):
                    if gap(j):
                        break
                    if cat(j) == "part":
                        part, end = items[j].val, items[j].end
                        break
                    if word(j) not in _PART_SKIP:
                        break
        if cue or part is not None:
            known = bool(ampm) or part is not None or hour >= 13 or hour == 0
            out.append(_Found((_resolve(hour, part, ampm), minute, known), start, end, True))
            k = last + 1
        else:
            k += 1
    return out


# ---------------------------------------------------------------- find_entities


def _decimal(v: Decimal) -> str:
    s = format(v, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def _money_value(v: Decimal) -> str:
    return str(int(v)) if v == int(v) else f"{v:.2f}"


def find_entities(text: str, language: str) -> list[Entity]:
    """Amounts, dates, times, phone numbers, codes and quantities, in text order.

    Names and addresses are not found: that needs more than word lists. `language` is accepted for the
    contract; digits and number words of all four languages are read whatever it is.
    """
    items = _items(text)
    out: list[Entity] = []

    def free(a: int, b: int) -> bool:
        return all(b <= e.char_start or a >= e.char_end for e in out)

    def add(kind: str, value: str, a: int, b: int) -> None:
        if free(a, b):
            out.append(Entity(kind, value, a, b))

    for d in _dates(text, items):
        y, m, day = d.value
        add("date", f"{y:04d}-{m:02d}-{day:02d}", d.start, d.end)
    for t in _times(text, items):
        add("time", f"{t.value[0]:02d}:{t.value[1]:02d}", t.start, t.end)
    for a in _amounts(text, items):
        if a.marked:
            add("amount", _money_value(a.value), a.start, a.end)

    percent_after = {items[k - 1].start for k, it in enumerate(items) if k and it.cat == "percent"}
    for run in _runs(text, items):
        segments: list[list[_Item]] = [[]]
        for it in run:
            if free(it.start, it.end) and it.start not in percent_after:
                segments[-1].append(it)
            else:
                segments.append([])
        for seg in segments:
            while seg and seg[0].soft:
                seg = seg[1:]
            while seg and seg[-1].soft:
                seg = seg[:-1]
            if not seg:
                continue
            chars = "".join(i.chars for i in seg)
            start, end = seg[0].start, seg[-1].end
            digits_only = chars.isdigit()
            before = [i for i in items if i.end <= start][-3:]
            keyed = any(i.cat == "codeword" for i in before)
            phone = _as_phone(chars) if digits_only else None
            if phone:
                if text[:start].rstrip().endswith("+"):
                    start = text[:start].rstrip().rfind("+")
                add("phone", phone, start, end)
            elif not digits_only and any(c.isdigit() for c in chars):
                add("code", chars, start, end)
            elif digits_only and (
                (len(seg) > 1 and len(chars) >= 4 and all(len(i.chars) <= 3 for i in seg))
                or (keyed and 3 <= len(chars) <= 8)
            ):
                add("code", chars, start, end)

    for k, it in enumerate(items):
        if it.cat == "unit":
            end = it.end
            if k + 1 < len(items) and items[k + 1].cat == "percent":
                end = items[k + 1].end
            add("quantity", _decimal(it.val), it.start, end)
    return sorted(out, key=lambda e: e.char_start)


def _as_phone(digits: str) -> str | None:
    for prefix in ("", "91", "0"):
        rest = digits[len(prefix) :]
        if digits.startswith(prefix) and len(rest) == 10 and rest[0] in "6789":
            return rest
    return None


# ---------------------------------------------------------------- names and addresses

_CONSONANTS = dict(
    zip(
        "कखगघङचछजझञटठडढणतथदधनपफबभमयरऱलळऴवशषसह",
        "k kh g gh n ch chh j jh n t th d dh n t th d dh n p ph b bh m y r r l l l v sh sh s h".split(),
        strict=True,
    )
)
_VOWELS = dict(zip("अआइईउऊऋएऐओऔऍऑ", "a a i i u u ri e e o o e o".split(), strict=True))
_MATRAS = dict(zip("\u093e\u093f\u0940\u0941\u0942\u0943\u0947\u0948\u094b\u094c\u0945\u0949",
                   "a i i u u ri e e o o e o".split(), strict=True))


def _romanise(word: str) -> str:
    """Rough Latin spelling of a Devanagari or Gujarati word; Latin passes through."""
    w = "".join(chr(ord(c) - 0x180) if "\u0a80" <= c <= "\u0aff" else c for c in word)
    w = unicodedata.normalize("NFD", w).replace("\u093c", "").replace("\u200c", "").replace("\u200d", "")
    if not any("\u0900" <= c <= "\u097f" for c in w):
        return w
    out = []
    for i, c in enumerate(w):
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if c in _CONSONANTS:
            out.append(_CONSONANTS[c])
            if nxt and nxt != "\u094d" and nxt not in _MATRAS:
                out.append("a")
            elif not nxt and (i == 0 or w[i - 1] == "\u094d"):  # कृष्ण keeps its last vowel
                out.append("a")
        elif c in _VOWELS:
            out.append(_VOWELS[c])
        elif c in _MATRAS:
            out.append(_MATRAS[c])
        elif c in "\u0901\u0902":
            out.append("m" if nxt in "पफबभम" and nxt else "n")
        elif c == "\u0903":
            out.append("h")
    return "".join(out)


@lru_cache(maxsize=4096)
def _keys(word: str) -> tuple[str, ...]:
    """Sound keys of a name: the plain one, then other readings of its spelling."""
    w = re.sub("[^a-z]", "", _romanise(word).casefold())
    for a, b in (("chh", "C"), ("ch", "C"), ("ksh", "ks"), ("sh", "s"), ("ph", "f"), ("ngh", "nh"),
                 ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("c", "k"), ("C", "c"),
                 ("aa", "a"), ("ee", "i"), ("oo", "u"), ("ou", "o"), ("au", "o")):
        w = w.replace(a, b)
    w = re.sub("([kgtdbj])h", r"\1", w)
    w = re.sub(r"(.)\1+", r"\1", w)
    w = re.sub("^[ie]y[ea]", "aya", w)  # अय्यर and ऐयर are Iyer
    w = re.sub("y$", "i", w)
    forms = (
        w, w.replace("ai", "e"),  # शेख
        re.sub("ahe(?=[^aeiou])", "eh", w),  # મહેતા is Mehta
        re.sub("ei$", "e", w),  # पांडे is Pandey
        re.sub("ao$", "av", w),  # राव is Rao
    )
    return tuple(dict.fromkeys(forms))


_VOWEL_SET = set("aeiou")


def _cost(a: str, b: str) -> float:
    def gap(s: str, i: int) -> float:
        c = s[i]
        if i == 0:
            return 1.0
        if c == "a":
            return 0.6 if i == len(s) - 1 else 0.2  # a last vowel tells Aditi from Aditya
        return 0.6 if c in _VOWEL_SET else 0.3 if c == "h" else 1.0

    def sub(x: str, y: str) -> float:
        if x == y:
            return 0.0
        if {x, y} == {"y", "i"}:
            return 0.2
        if {x, y} == {"a", "e"}:  # Banerjee, बनर्जी
            return 0.5
        return 0.7 if x in _VOWEL_SET and y in _VOWEL_SET else 1.0

    row = [0.0]
    for j in range(len(b)):
        row.append(row[-1] + gap(b, j))
    for i, x in enumerate(a):
        prev, row[0] = row[0], row[0] + gap(a, i)
        for j, y in enumerate(b):
            prev, row[j + 1] = row[j + 1], min(row[j + 1] + gap(a, i), row[j] + gap(b, j), prev + sub(x, y))
    return row[-1]


def _size(key: str) -> int:
    return max(2, sum(c not in _VOWEL_SET for c in key) + (key[:1] in _VOWEL_SET))


def name_similarity(a: str, b: str) -> float:
    """0 to 1 for two single words in any of Latin, Devanagari or Gujarati."""
    best = 0.0
    for i, x in enumerate(_keys(a)):
        for j, y in enumerate(_keys(b)):
            # One other reading explains a difference in spelling; two would make Dubey and Dubai the same.
            if x and y and not (i and j):
                best = max(best, 1 - _cost(x, y) / max(_size(x), _size(y)))
    return best


_NAME_WORD = re.compile(
    r"[\u0900-\u0963\u0971-\u097f\u200c\u200d]+|[\u0a80-\u0ae5\u0af1-\u0aff\u200c\u200d]+|[A-Za-z]+"
)


def _match_name(value: str, heard: str) -> Match:
    want = _NAME_WORD.findall(value)
    got = list(_NAME_WORD.finditer(heard))
    if not want or not got:
        return Match(False, None, 0.0, "no words")

    @cache
    def best(i: int, j: int) -> tuple[float, int]:
        """Best (worst word score, end index) for want[i:] starting at heard word j."""
        if i == len(want):
            return 1.0, j
        top = (0.0, j)
        for a, b in ((1, 1), (1, 2), (2, 1)):
            if i + a <= len(want) and j + b <= len(got):
                s = name_similarity("".join(want[i : i + a]), "".join(g[0] for g in got[j : j + b]))
                if s > top[0]:
                    rest, end = best(i + a, j + b)
                    if min(s, rest) > top[0]:
                        top = (min(s, rest), end)
        return top

    score, start, end = max((best(0, j)[0], j, best(0, j)[1]) for j in range(len(got)))
    said = heard[got[start].start() : got[end - 1].end()] if end > start else None
    found = score >= NAME_THRESHOLD
    return Match(found, said, round(score, 3), "phonetic" if found else "no close words")


# Common address words as they are written in each script.
_ADDRESS_ALIASES = {
    _fold(w): latin
    for latin, words in {
        "flat": "फ्लैट फ्लॅट ફ્લેટ",
        "road": "रोड રોડ",
        "street": "स्ट्रीट સ્ટ્રીટ",
        "gate": "गेट ગેટ",
        "floor": "फ्लोर फ्लोअर ફ્લોર",
        "plot": "प्लॉट પ્લોટ",
        "sector": "सेक्टर સેક્ટર",
        "block": "ब्लॉक બ્લોક",
        "building": "बिल्डिंग બિલ્ડિંગ",
        "colony": "कॉलोनी कॉलनी કોલોની",
        "society": "सोसायटी सोसाइटी સોસાયટી",
        "tower": "टावर टॉवर ટાવર",
    }.items()
    for w in words.split()
}


_FLOORS = {_fold(w) for w in "floor मंज़िल मंजिल मजला માળ માળે".split()}


@dataclass(frozen=True)
class _Part:
    """One piece of an address: a word, or a whole run of digits and letters ("B-204" is B204)."""

    text: str
    number: bool
    firm: str = ""  # a number without the everyday words at its ends that are also letter names


def _address_parts(text: str) -> list[_Part]:
    items = _items(text)
    for it in items:
        if it.cat == "ordinal":
            it.chars = ""  # "Flat 12, 3rd Cross" is not 123
    runs = {id(run[0]): run for run in _runs(text, items)}
    parts = []
    for it in items:
        if run := runs.get(id(it)):
            firm = list(run)
            if len(run) > 1 and run[-1].text == "I" and re.match(r" [a-z]", text[run[-1].end :]):
                firm.pop()  # "Flat 12 I think"
            while firm and firm[-1].soft:
                firm.pop()
            while firm and firm[0].soft:
                firm.pop(0)
            parts.append(_Part("".join(i.chars for i in run), True, "".join(i.chars for i in firm)))
        elif it.chars:
            continue  # inside a run that is already there
        elif it.cat in ("ordinal", "unit"):
            parts.append(_Part(_decimal(it.val), True, _decimal(it.val)))
        else:
            words = _NAME_WORD.findall(it.text)
            parts += [_Part(_ADDRESS_ALIASES.get(_fold(w), w), False) for w in words]
    return parts


def _heard_at(want: _Part, got: list[_Part]) -> list[int]:
    """Where in `got` a part of the address was heard. A word may be heard as two."""
    if want.number:
        return [i for i, g in enumerate(got) if g.number and want.text in (g.text, g.firm)]
    out = []
    for i, g in enumerate(got):
        if g.number:
            continue
        pair = g.text + got[i + 1].text if i + 1 < len(got) and not got[i + 1].number else g.text
        if max(name_similarity(want.text, g.text), name_similarity(want.text, pair)) >= NAME_THRESHOLD:
            out.append(i)
    return out


def _match_address(value: str, heard: str) -> Match:
    """Every part of the address must be heard. A number that is not in the address must not be heard next to
    one of its numbers or among its parts, unless it is a floor; elsewhere it does not matter."""
    want, got = _address_parts(value), _address_parts(heard)
    if not want:
        return Match(False, None, 0.0, "empty address")

    def is_floor(p: _Part) -> bool:
        return not p.number and _fold(p.text) in _FLOORS

    # "Flat 12, 2nd floor": saying the floor as well does not make it another flat
    floors = set() if any(map(is_floor, want)) else {i for i, p in enumerate(got[1:]) if is_floor(p)}
    places = [_heard_at(w, got) for w in want]

    def around(center: int) -> tuple[int, int, bool]:
        """(parts heard, numbers that do not belong, no number missing), with each part nearest to center."""
        taken: set[int] = set()
        numbers_ok, hits = True, 0
        for w, at in zip(want, places, strict=True):
            free = [i for i in at if not w.number or i not in taken]
            if free:
                hits += 1
                taken.add(min(free, key=lambda i: abs(i - center)))
            elif w.number:
                numbers_ok = False
        inside = range(min(taken), max(taken)) if taken else ()
        extra = [i for i in inside if got[i].number and got[i].firm and i not in taken | floors]
        return hits, len(extra), numbers_ok

    centers = sorted({i for at in places for i in at}) or [0]
    hits, extra, numbers_ok = max((around(c) for c in centers), key=lambda r: (r[0], -r[1]))
    found = hits == len(want) and not extra
    if found:
        how = "all parts"
    elif not numbers_ok:
        how = "wrong or missing number"
    else:
        how = "extra number" if extra else "missing words"
    return Match(found, heard if hits else None, round(hits / (len(want) + extra), 3), how)


# ---------------------------------------------------------------- match


def _closest(want: str, options: list[tuple[str, str]], how: str) -> Match:
    """A miss: report the closest thing that was heard."""
    if not options:
        return Match(False, None, 0.0, how)
    score, heard = max((SequenceMatcher(None, want, v).ratio(), h) for v, h in options)
    return Match(False, heard, round(min(score, 0.99), 3), how)


def _hundred_closed(text: str) -> str:
    """`text` with a comma after "eighteen hundred" where single digits follow it, so that a number read in
    groups ("eighteen hundred one zero six") is not read as 1801, 0, 6."""
    toks = _tokens(text)

    def digit(k: int) -> bool:
        t = toks[k]
        return t.type == "word" and t.cat == "unit" and t.val < 10

    cuts = []
    for k in range(len(toks) - 2):
        fused = toks[k].cat == "fused" and toks[k].val >= 1100
        before = toks[k - 1] if k else None
        after = toks[k].cat == "hundred" and before is not None and before.cat == "unit"
        after = after and 11 <= float(before.val) <= 99
        if (fused or after) and digit(k + 1) and digit(k + 2):
            cuts.append(toks[k].end)
    for at in reversed(cuts):
        text = f"{text[:at]},{text[at:]}"
    return text


def _match_chars(want: str, heard: str, phone: bool) -> Match:
    found = _match_sequence(want, heard, phone)
    if not found.found and (split := _hundred_closed(heard)) != heard:
        again = _match_sequence(want, split, phone)
        if again.found:
            return again
    return found


def _match_sequence(want: str, heard: str, phone: bool) -> Match:
    items = _items(heard, spelled_out=any(c.isalpha() for c in want))
    if phone:
        want = _as_phone(want) or want
    forms = {want, f"91{want}", f"0{want}"} if phone else {want}
    runs = _runs(heard, items)
    longest = max(map(len, forms))
    for run in runs:
        for p in range(len(run)):
            got = ""
            for q in range(p, len(run)):
                got += run[q].chars
                if len(got) > longest:
                    break
                if got not in forms:
                    continue
                around = [run[x] for x in (p - 1, q + 1) if 0 <= x < len(run)]
                extends = any(
                    not a.soft and (a.chars.isdigit() or (not phone and len(a.chars) == 1)) for a in around
                )
                if not extends:
                    return Match(True, _span_text(heard, run[p], run[q]), 1.0, "character sequence")
    options = [("".join(i.chars for i in r), _span_text(heard, r[0], r[-1])) for r in runs]
    return _closest(want, options, "different characters")


def _match_number(kind: str, value: str, heard: str) -> Match:
    want = Decimal(value.replace(",", ""))
    items = _items(heard)
    found = _amounts(heard, items)
    if kind == "amount":
        marked = [f for f in found if f.marked]
        others = [] if marked else _dates(heard, items, loose=True) + _times(heard, items)
        spans = [(f.start, f.end) for f in others]
        found = marked or [f for f in found if not any(a <= f.start < b for a, b in spans)]
        if not marked:  # "one two four five zero": an amount confirmed digit by digit
            for run in _runs(heard, items):
                chars = "".join(i.chars for i in run)
                if len(run) > 1 and chars.isdigit() and all(len(i.chars) == 1 for i in run):
                    found = [f for f in found if not run[0].start <= f.start < run[-1].end]
                    found.append(_Found(Decimal(chars), run[0].start, run[-1].end))
    else:
        found = [_Found(i.val, i.start, i.end) for i in items if i.cat in ("unit", "ordinal")]
    for f in found:
        if f.value == want:
            return Match(True, heard[f.start : f.end], 1.0, "number")
    options = [(_decimal(f.value), heard[f.start : f.end]) for f in found]
    return _closest(_decimal(want), options, "different number" if found else "no number")


def _match_date(value: str, heard: str) -> Match:
    y, m, d = (int(x) for x in value.split("-"))
    best = Match(False, None, 0.0, "no date")
    for f in _dates(heard, _items(heard), loose=True):
        hy, hm, hd = f.value
        parts = [(m, hm)] + ([(d, hd)] if d else []) + ([(y, hy)] if y else [])
        score = sum(a == b for a, b in parts) / len(parts)
        said = heard[f.start : f.end]
        if score == 1:
            return Match(True, said, 1.0, "date parts")
        if score >= best.score:
            how = "year missing" if y and not hy else "day missing" if d and not hd else "different date"
            best = Match(False, said, round(score, 3), how)
    return best


def _match_time(value: str, heard: str) -> Match:
    hour, minute = (int(x) for x in value.split(":"))
    items = _items(heard)
    best = Match(False, None, 0.0, "no time")
    loose = None
    for f in _times(heard, items, loose=True):
        h, mi, known = f.value
        said = heard[f.start : f.end]
        if (h, mi) == (hour, minute):
            return Match(True, said, 1.0, "24h" if known else "same clock reading")
        if not known and mi == minute and h % 12 == hour % 12:
            loose = Match(True, said, 0.9, "12h without part of day")
        else:
            best = Match(False, said, 0.5 if mi == minute or h % 12 == hour % 12 else 0.0, "different time")
    return loose or best


def match(kind: str, value: str, heard_text: str, language: str) -> Match:
    """Does the transcript `heard_text` carry `value` (canonical, as SpanKind defines it)?"""
    kind = str(kind)
    if kind in ("amount", "quantity"):
        return _match_number(kind, value, heard_text)
    if kind in ("phone", "code"):
        return _match_chars(value.upper(), heard_text, kind == "phone")
    if kind == "date":
        return _match_date(value, heard_text)
    if kind == "time":
        return _match_time(value, heard_text)
    if kind == "name":
        return _match_name(value, heard_text)
    if kind == "address":
        return _match_address(value, heard_text)
    raise ValueError(f"unknown kind {kind!r}")
