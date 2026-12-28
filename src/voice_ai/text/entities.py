"""Find critical values in text, and score whether a transcript carries a value.

Recognisers format the same value many ways: digits in any script, number words in any of the four
languages (also English words inside a Hindi sentence), grouped digits, "double seven", spelled
letters. Everything here works on one token stream, so the sentence's language does not matter.
The word lists need a native speaker's check.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from functools import cache, lru_cache
from math import prod

from . import ranges, spoken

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
    w = w.replace("\u0901", "\u0902").replace("\u0a81", "\u0a82").replace("\u0902\u0902", "\u0902")
    w = re.sub("[ङञणनम]\u094d(?=[क-भ])", "\u0902", w)
    w = re.sub("[ઙઞણનમ]\u0acd(?=[ક-ભ])", "\u0a82", w)
    return w.translate(str.maketrans("\u0940\u0942\u0908\u090a\u0ac0\u0ac2\u0a88\u0a8a",
                                     "\u093f\u0941\u0907\u0909\u0abf\u0ac1\u0a87\u0a89"))


# Other spellings of numbers that recognisers and people write.
_NUMBER_VARIANTS = {
    0: "ज़ीरो जीरो झिरो झीरो ઝીરો જીરો શૂન્ય શૂન્યા સુન્ય शुन्य शून्या शुण्य सिफ़र",
    1: "वन વન",
    2: "टू ટુ ટૂ",
    3: "थ्री थ्रि त्री થ્રી ત્રી",
    4: "फोर फ़ोर ફોર",
    5: "फाइव फ़ाइव फाइव्ह फाईव्ह ફાઇવ ફાઈવ पांच पाँच પાંચ પાચ",
    6: "सिक्स સિક્સ छ छः छे छै साहा",
    7: "सेवन सेवेन सेव्हन સેવન",
    8: "एट ऐट एइट એઇટ એટ",
    9: "नाइन નાઇન નાઈન",
    10: "टेन ટેન",
    11: "इलेवन इलेव्हन ઇલેવન अक्रा",
    12: "ट्वेल्व ट्वेल्व्ह ટ્વેલ્વ",
    13: "थर्टीन थरटीन થર્ટીન",
    14: "फोर्टीन फॉर्टीन ફોર્ટીન",
    15: "फिफ्टीन पन्द्रह पंदरा ફિફ્ટીન ફિફટીન",
    16: "सिक्सटीन सिक्स्टीन સિક્સટીન સિક્સ્ટીન",
    17: "सेवेंटीन सेवंटीन सेवनटीन सेव्हंटीन सेव्हेंटीन सतरह સેવન્ટીન સેવેન્ટીન",
    18: "एटीन अट्ठारह એઇટીન એઈટીન એટીન",
    19: "नाइनटीन नाइंटीन उन्निस નાઇન્ટીન નાઈન્ટીન નાઇનટીન",
    20: "ट्वेंटी ટ્વેન્ટી",
    25: "पचीस પચીસ",
    26: "छब्बिस",
    30: "थर्टी થર્ટી",
    40: "फोर्टी फॉर्टी ફોર્ટી",
    50: "फिफ्टी ફિફ્ટી",
    60: "सिक्सटी सिक्स्टी સિક્સટી સિક્સ્ટી",
    70: "सेवेंटी सेवंटी सेव्हंटी सेव्हेंटी સેવન્ટી સેવેન્ટી",
    80: "एटी एइटी એઇટી એઈટી એટી",
    90: "नाइंटी नाइन्टी નાઇન્ટી નાઈન્ટી",
}
# More spellings of the Indic number words.
_INDIC_VARIANTS = {
    28: "अठ्ठाईस अठाईस अट्ठावीस अठावीस અઠાવીસ",
    26: "છવીસ",
    27: "સત્યાવીસ સત્તયાવીસ સત્તવીસ સતવીસ सतवीस",
    29: "उन्तीस",
    31: "इकत्तीस",
    33: "तेहेतीस तेतीस",
    39: "उन्तालीस ઓગણચાળીસ",
    40: "ચાળીસ",
    41: "એકતાળીસ",
    42: "બેતાળીસ",
    43: "તેતાળીસ",
    44: "चवालीस चव्वालीस ચુમ્માલીસ ચુંમાળીસ ચુમ્માળીસ",
    35: "પેંત્રીસ",
    45: "પિસ્તાળીસ पंच्चाळीस",
    46: "छयालीस शेहेचाळीस છેતાળીસ",
    47: "સુડતાળીસ",
    48: "અડતાળીસ",
    49: "उन्चास",
    50: "पच्चास",
    53: "तिरेपन",
    54: "चव्वन",
    55: "पच्छपन",
    59: "उन्सठ",
    61: "एकसष्ठ",
    62: "बासष्ठ",
    63: "तिरेसठ त्रेसष्ठ",
    64: "चौसष्ठ",
    65: "पासष्ठ",
    66: "सहासष्ठ",
    67: "सदुसष्ठ",
    68: "अडुसष्ठ",
    69: "उन्हत्तर ઓગણોસિત્તેર ઓગણસિત્તેર ઓગણોતેર उनत्तर",
    75: "पिचहत्तर पछत्तर पच्छत्तर पंचात्तर पंच्यात्तर पंचेहत्तर",
    77: "सतत्तर",
    78: "अठत्तर अठ्याहत्तर",
    79: "उनासी उन्नासी ઓગણએંસી ઓગણ્યાએંસી ઓગણ્યાએંશી ઓગણાએંશી",
    80: "એંશી",
    81: "एक्याऐंशी एक्यांशी એક્યાશી",
    82: "ब्यांशी બ્યાશી",
    83: "त्र्यांशी ત્યાશી",
    84: "चौऱ्यांशी ચોર્યાશી",
    85: "पंचाऐंशी पंच्यांशी પંચાશી",
    86: "शहांशी છ્યાશી",
    87: "सत्याऐंशी सत्यांशी सत्याइशी सत्यांऐंशी સિત્યાશી",
    88: "अठासी अठ्याऐंशी अठ्यांशी અઠ્યાશી",
    89: "નેવ્યાશી",
    91: "इक्यानबे एक्याण्णव",
    92: "बानबे",
    93: "तिरानबे",
    94: "चौरानबे",
    95: "पंचानबे पंचानवे पचानबे",
    96: "छियानबे",
    97: "सत्तानबे सत्याण्णव",
    98: "अट्ठानबे अठ्ठानवे अठ्याण्णव",
    99: "निन्यानबे नव्यानव नव्याननव નવાણું",
}
_EN_TENS = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
_LETTER_NAMES = {
    "A": "ए એ", "B": "बी બી", "C": "सी સી", "D": "डी ડી", "E": "ई ઈ", "F": "एफ़ એફ", "G": "जी જી",
    "H": "एच એચ", "I": "आई આઈ", "J": "जे જે", "K": "के કે", "L": "एल એલ", "M": "एम એમ", "N": "एन એન",
    "O": "ओ ઓ", "P": "पी પી", "Q": "क्यू ક્યુ", "R": "आर આર", "S": "एस એસ", "T": "टी ટી", "U": "यू યુ",
    "V": "वी व्ही વી", "W": "डब्ल्यू डब्लू डबल्यू ડબલ્યુ ડબ્લ્યુ ડબ્લુ", "X": "एक्स એક્સ", "Y": "वाई वाय વાય વાઈ",
    "Z": "ज़ेड झेड ઝેડ",
}  # fmt: skip
# Letter names that are also everyday words: usable inside a code, never its evidence on their own.
_SOFT_LETTERS = {_fold(w) for w in "ए ई ओ के जी आई टी सी पी यू जे वी એ ઈ ઓ કે જી આઈ ટી સી પી".split()}
_PLAIN_WORDS = {"otp", "pin", "pnr", "id", "cvv", "sms", "rs", "inr", "am", "pm"}


# English number words as written in Indian scripts are the variants that are not Indic words.
_EN_TENS_ANY = _EN_TENS | set(
    " ".join(_NUMBER_VARIANTS[n] for n in range(30, 100, 10)).split() + _NUMBER_VARIANTS[20].split()
)
_EN_UNITS_ANY = set(spoken.EN[1:10]) | set(spoken.EN_ORDINALS[:9]) | set(
    "वन વન टू ટુ ટૂ थ्री थ्रि त्री થ્રી ત્રી फोर फ़ोर ફોર फाइव फ़ाइव फाइव्ह फाईव्ह ફાઇવ ફાઈવ सिक्स સિક્સ सेवन सेवेन "
    "सेव्हन સેવન एट ऐट एइट એઇટ એટ नाइन નાઇન નાઈન".split()
)


# Other spellings of the month names.
_MONTH_VARIANTS = {
    1: "जनुअरी जनवारी जन्वरी जन्वई जमवरी जैनुअरी जॅन्युअरी जान्युअरी जान्युआरी जानुआरी जानुवारी जानेवरी "
       "જાનુઆરી જાન્યુવારી જાનેવારી જનવરી",
    2: "फेब्रुअरी फेब्रुआरी फेबुवारी फेब्रुवरी फर्वरी ફેબ્રુઆરી ફેબ્રુવારી ફેબુઆરી ફેબ્રુઅરી ફરવરી",
    3: "मर्च",
    4: "अप्रेल ऐप्रिल एप्रैल एप्रेल एपरिल एपरेल અપ્રિલ એપ્રલ",
    7: "जुलाय जुलय जुले જુલાય",
    8: "अगस्त आगस्त अगस्ट ऑगष्ट ऑगस्त ओगस्ट ओगस ઓગસ્ટ ઑગષ્ટ ઓગષ્ટ ઑગસ્ત ઓગસ્ત અગસ્ત",
    9: "सितम्बर सप्टेंबर सेप्टेंबर सप्तंबर सप्टेबर સેપ્ટેમ્બર સપ્ટેબર સપ્ટેમબર સેપ્ટેમબર sept",
    10: "ऑक्टोबर अक्तूबर अक्टोबर ऑक्टूबर ओक्टोबर ઓક્ટોબર ઓક્ટોમ્બર ઑક્ટોમ્બર ઓકટોબર ઑકટોબર અક્ટોબર",
    11: "नोवेंबर नवेंबर नोव्हंबर નોવેમ્બર નવંબર",
    12: "डिसंबर दिसेंबर દિસેમ્બર ડિસમ્બર",
}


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
    for tens in range(20, 100, 10):  # "twentyseven", "thirtyfirst"
        for one in range(1, 10):
            entries.append((f"{spoken.EN[tens]}{spoken.EN[one]}", "unit", tens + one))
            if tens < 40:
                entries.append((f"{spoken.EN[tens]}{spoken.EN_ORDINALS[one - 1]}", "ordinal", tens + one))
    for i, (a, b) in enumerate(zip(spoken.MR_HUNDREDS, spoken.GU_HUNDREDS, strict=True), 1):
        entries += [(a, "fused", i * 100), (b, "fused", i * 100)]
    entries += _words("fused", 100, "शंभर")
    for n in range(11, 20):  # years: एकोणीसशे, ઓગણીસસો
        entries += [(f"{spoken.MR[n]}शे", "fused", n * 100), (f"{spoken.GU[n]}સો", "fused", n * 100)]
    entries += _words("fused", 500, "પંચસો")
    entries += _words("fused", 1800, "अट्राशे")
    entries += _words("hundred", 100, "सौ शे સો hundred हंड्रेड हंड्रेट હંડ્રેડ")
    entries += _words("scale", 1000, "हज़ार હજાર હાજાર હઝાર thousand थाउज़ेंड थाउजंड थाउसंड થાઉઝન્ડ થાઉસન્ડ")
    entries += _words("scale", 10**6, "million millions मिलियन મિલિયન")
    entries += _words("scale", 10**9, "billion billions बिलियन બિલિયન")
    entries += _words("scale", 10**12, "trillion trillions ट्रिलियन ટ્રિલિયન")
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
    entries += _words("mod", Decimal("-0.25"), "पौने पावणे પોણા પોણો पौणे पावने")
    for n, word in enumerate(spoken.MR[1:], 1):  # Marathi writes साडेपाच as one word
        entries.append((f"साडे{word}", "fused_frac", n + Decimal("0.5")))
        entries.append((f"सव्वा{word}", "fused_frac", n + Decimal("0.25")))
        entries.append((f"पावणे{word}", "fused_frac", n - Decimal("0.25")))
    for n, word in enumerate(spoken.HI[1:], 1):  # some write साढ़ेसात, સાડાસાત
        entries.append((f"साढ़े{word}", "fused_frac", n + Decimal("0.5")))
        entries.append((f"सवा{word}", "fused_frac", n + Decimal("0.25")))
        entries.append((f"पौने{word}", "fused_frac", n - Decimal("0.25")))
    for n, word in enumerate(spoken.GU[1:], 1):
        entries.append((f"સાડા{word}", "fused_frac", n + Decimal("0.5")))
        entries.append((f"સવા{word}", "fused_frac", n + Decimal("0.25")))
        entries.append((f"પોણા{word}", "fused_frac", n - Decimal("0.25")))
    entries += _words("fused", 125, "सव्वाशे સવાસો")
    entries += _words("fused", 75, "पाऊणशे પોણોસો")
    for n, (a, b) in enumerate(zip(spoken.MR_HUNDREDS[1:], spoken.GU_HUNDREDS[1:], strict=True), 2):
        entries += [(f"सव्वा{a}", "fused", n * 100 + 25), (f"સવા{b}", "fused", n * 100 + 25)]
        entries += [(f"पावणे{a}", "fused", n * 100 - 25), (f"પોણા{b}", "fused", n * 100 - 25)]
        entries.append((f"સાડા{b}", "fused", n * 100 + 50))
    entries += _words("repeat", 2, "double डबल ડબલ")
    entries += _words("repeat", 3, "triple ट्रिपल ट्रिप्पल ટ્રિપલ")
    entries += _words("point", None, "point दशमलव दशांश पूर्णांक पॉइंट पॉईंट પોઇન્ટ પોઈન્ટ દશાંશ")
    entries += _words("point", None, "पोइंट पाइंट प्वाइंट प्वॉइंट पॉइट પૉઇન્ટ પોઇટ પોયન્ટ પ્વાઇન્ટ દશાંસ દશમલવ")
    entries += _words("and", None, "and एंड अँड अ‍ॅंड ॲंड ऍंड એન્ડ")
    for lang, months in spoken.MONTHS.items():
        entries += [(m, "month", i) for i, m in enumerate(months, 1)]
        if lang == "en":
            entries += [(m[:3], "month", i) for i, m in enumerate(months, 1) if m != "May"]
    for i, words in _MONTH_VARIANTS.items():
        entries += _words("month", i, words)
    for n, word in enumerate(spoken.EN_ORDINALS, 1):
        if " " not in word:
            entries.append((word, "ordinal", n))
    entries += _words("ordinal", 1, "पहली पहला पहिली पहिला પહેલી પહેલો")
    entries += _words("ordinal", 2, "दूसरी दूसरा दुसरी બીજી")
    entries += _words("ordinal", 3, "तीसरी तीसरा तिसरी ત્રીજી")
    entries += _words("ordinal", 4, "चौथी चौथा ચોથી")
    entries += _words("rupee", None, "रुपये रुपया रुपए रुपयांचे रुपयांची रुपयांचा रु રૂપિયા રૂપિયો રૂ rupees rupee rs inr")
    entries += _words("rupee", None, "रुपीज़ रुपीझ रुपीस रुपी रुपे रुपय रुपई रुपयेस रुपिया "
                      "રુપીઝ રુપીજ રૂપીસ રૂપી રૂપ્યા રૂપયા")
    entries += _words("paise", None, "पैसे पैसा पैशे પૈસા પૈસો પઇસા પઈસા paise paisa")
    # Marathi before an ending: पन्नास पैशांचे, पैशांना. The two after them are not in _ENDINGS.
    entries += _words("paise", None, "पैशां पैशा पैशांवर पैशांपेक्षा पैसेच पैसेही")
    entries += _words("percent", None, "प्रतिशत परसेंट फ़ीसदी टक्के टक्का टका ટકા પર્સન્ટ percent")
    entries += _words("part", 0, "सुबह सवेरे सकाळी સવારે morning")
    entries += _words("part", 1, "दोपहर दुपारी બપોરે afternoon")
    entries += _words("part", 2, "शाम संध्याकाळी સાંજે evening")
    entries += _words("part", 3, "रात रात्री રાત્રે night")
    entries += _words("part", 0, "सकाळ पहाट पहाटे तड़के भोर સવાર પરોઢે")
    entries += _words("part", 1, "दुपार બપોર")
    entries += _words("part", 2, "संध्याकाळ सायंकाळ सायंकाळी सांयकाळी સાંજ")
    entries += _words("part", 3, "रात्र રાત")
    entries += _words("part", 0, "सुबा प्रातः मॉर्निंग मोर्निंग सकाली સાવારે સ્વારે મોર્નિંગ mornings")
    entries += _words("part", 1, "noon midday आफ्टरनून अफ्टरनून मध्यान्ह दुपरी આફ્ટરનૂન બપૂરે afternoons")
    entries += _words("part", 2, "इवनिंग इव्हिनिंग संध्याकाली संध्याकारी संध्याकाई ઇવનિંગ evenings")
    entries += _words("part", 3, "नाइट मध्यरात्रि मध्यरात्र अर्धरात्रि रात्रौ रातरी નાઇટ મધરાત મધ્યરાત્રિ")
    entries += _words("part", 3, "midnight tonight nights")
    entries += _words("measure", None, "घंटे घंटा सेकंड दिन तास सेकंद दिवस કલાક સેકન્ડ દિવસ hour hours day days "
                      "seconds minute")
    entries += _words("ampm", "am", "am एएम એએમ")
    entries += _words("ampm", "pm", "pm पीएम પીએમ")
    entries += _words("oclock", None, "बजे वाजता वज़ता વાગ્યે વાગે વાગીએ વાગીયે વાગ્ય વાગ્યા o'clock")
    # With an ending of its own: "पाच वाजेपर्यंत", "પાંચ વાગ્યાથી".
    entries += _words("oclock", None, "वाजेपर्यंत वाजेपासून वाजेनंतर "
                      "વાગ્યાથી વાગ્યાના વાગ્યાની વાગ્યાનો વાગ્યાનું વાગ્યાને વાગ્યાસુધી")
    entries += _words("past", None, "बजकर बचकर वजकर बज बच वाजून वाजन वाजूं वाजुम વાગીને વાગ્યેને વાગીમે બજ બચ")
    entries += _words("minute", None, "मिनट मिनिट मिनिटे मिनिटांनी मिनित मिनिते मिन्टे "
                      "મિનિટ મિનિટે મિનટ મિનીત મિન્ટે મિનેટે minutes")
    entries += _words("sep", None, "plus प्लस પ્લસ dash hyphen slash डैश हाइफन हायफन स्लैश ડેશ હાઇફન સ્લેશ")
    entries += _words("sep", None, "dashes underscore dot डॅश डेश हायफ़न हैफन स्लॅश अंडरस्कोर अंडरस्कोअर डॉट "
                      "ડૅશ ડૈશ હાયફન સ્લૅશ અંડરસ્કોર ડોટ ડૉટ")
    entries += _words("codeword", None, "otp pin cvv ओटीपी पिन ઓટીપી પિન code कोड કોડ")
    for letter, names in _LETTER_NAMES.items():
        entries += _words("letter", letter, names)

    out: dict[str, tuple[str, object]] = {}
    for word, cat, val in entries:
        key = _fold(word)
        if out.setdefault(key, (cat, val)) != (cat, val):
            raise ValueError(f"word list clash on {word!r}: {out[key]} and {(cat, val)}")
    return out


# A second consonant of a pair, or its breathed form: सत्ताईस and सताईस, पच्चास and पचास, अट्ठावन and अठावन.
_PAIR = re.compile("([क-हક-હ])[\u094d\u0acd](?=([क-हક-હ]))")
_BREATHED = dict(zip("कगचजटडतदपबકગચજટડતદપબ", "खघछझठढथधफभખઘછઝઠઢથધફભ", strict=True))


def _rough(key: str) -> str:
    """Spelling key of a number word without doubled consonants, nasals, or the y of पंच्याहत्तर."""
    key = _PAIR.sub(lambda m: "" if m[2] in (m[1], _BREATHED.get(m[1])) else m[0], key)
    key = re.sub("[\u094d\u0acd][यય](?=[\u093e\u0abe])|[\u0902\u0a82]", "", key)
    return key.translate(str.maketrans("ळणशળણશ", "लनसલનસ"))


@lru_cache
def _rough_numbers() -> dict[str, tuple[str, object]]:
    """Rough keys of the Indic numbers from 20 up. A key that two numbers share is left out."""
    out: dict[str, tuple[str, object] | None] = {}
    for key, entry in _lexicon().items():
        if entry[0] == "unit" and entry[1] >= 20 and not key.isascii() and len(rough := _rough(key)) >= 4:
            if out.setdefault(rough, entry) != entry:
                out[rough] = None
    return {k: v for k, v in out.items() if v}


def _lookup(key: str) -> tuple[str, object] | None:
    return _lexicon().get(key) or (None if key.isascii() else _rough_numbers().get(_rough(key)))


# Marathi and Gujarati case endings and postpositions that are written onto a word.
_ENDINGS = tuple(
    _fold(e)
    for e in (
        "पर्यंत पासून साठी मध्ये नंतर तील च्या ला ना ने नी ची चे चा चं त "
        "સુધી માટે નાં ના ની નું નો ને થી માં એ \u0ac7"
    ).split()
)
# A short ending on a short stem is usually another word (बारात, સોનું), so numbers need three letters.
_ENDING_CATS = {"month", "scale", "part", "minute", "measure", "rupee", "paise", "hundred", "unit", "fused",
                "fused_frac"}  # fmt: skip


def _lookup_stem(word: str, depth: int = 0) -> tuple[str, object] | None:
    """(category, value) of a word that carries a case ending: डिसेंबरला, हजारांची, સવારના."""
    for ending in _ENDINGS:
        if len(word) <= len(ending) or not word.endswith(ending):
            continue
        stem = word[: -len(ending)]
        # the oblique form before an ending: हजारां-ची, लाखा-ला
        for base in (stem, stem.removesuffix("\u093e\u0902"), stem.removesuffix("\u093e")):
            got = _lookup(base)
            if not got or got[0] not in _ENDING_CATS:
                continue
            if got[0] in ("unit", "hundred", "fused", "fused_frac") and (len(base) < 3 or ending == "त"):
                continue
            if base != stem and got[0] not in ("scale", "hundred", "minute"):
                continue
            return got
        if (got := _lookup(stem.removesuffix("\u0902"))) == ("scale", 10**7):  # कोटीं-चे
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
    out = []
    for m in _TOKEN.finditer(text):
        kind = next(k for k in ("date", "time", "num", "ampm", "word", "sym") if m[k] is not None)
        t = _Token(kind, m[0], m.start(), m.end())
        if kind == "num":
            raw = "".join(str(int(c)) if c.isdecimal() else c for c in m["num"] if c != ",")
            t.cat, t.val = "ordinal" if m["suffix"] else "unit", raw
        elif kind == "word":
            got = None if m[0] == "DOT" else _lookup(_fold(m[0]))  # "DOT 4821" is a code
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


_HUNDREDS = frozenset(range(100, 1000, 100))


def _number(text: str, toks: list[_Token], i: int) -> tuple[Decimal, str, int, str] | None:
    """Read one number starting at token i: (value, characters, next index, "unit" or "ordinal")."""
    total, cur, last_scale = Decimal(0), None, None
    after_hundred = tens = crores = False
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
            elif total and v < 100 and v == int(v) and cur in _HUNDREDS and toks[j - 1].type == "num":
                cur += v  # दोन हजार 300 चव्वेचाळीस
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
            elif nxt.cat == "fused" and nxt.val % 100 == 0 and joined(j + 1):  # सव्वा तीनशे, સાડા ચારસો
                cur, after_hundred, tens = nxt.val + 100 * t.val, True, False
                j += 2
                continue
            else:
                break
        elif cat == "plus":  # "and a half", from _with_parts
            if cur is None or cur != int(cur):
                break
            cur += t.val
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
                apart = cur is not None and toks[j - 1].type == "num"  # "5 lakh 2 crore" is two numbers
                if t.val != 10**7 or crores or last_scale == 10**6 or apart:
                    break
                total, cur = Decimal(0), total + (cur or 0)  # "1.5 lakh crore", "fifty thousand crore"
            crores = crores or t.val >= 10**7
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


# Parts of one that stand alone. They are read for amounts and quantities only: "आधी" is also Marathi for
# "before", so it is left out, and "सवा" beside a clock word belongs to the time. Needs native review.
_PARTS_OF_ONE = {
    _fold(w): Decimal(val)
    for val, words in {
        "0.5": "आधा आधे अर्धा अर्धे अर्धी अर्ध्या અડધો અડધી અડધું અડધા અર્ધો અર્ધી અર્ધું અર્ધા",
        "0.25": "पाव चौथाई પા પાવ",
        "0.75": "पौन पौना पौने पाऊण પોણો પોણી પોણું પોણા",
        "1.25": "सवा सव्वा સવા",
    }.items()
    for w in words.split()
}
_BILLION = {_fold(w) for w in "अरब अब्ज અબજ".split()}  # only after a number: "अरब" is also Arab
_WRITTEN_PARTS = {"\u00bd": Decimal("0.5"), "\u00bc": Decimal("0.25"), "\u00be": Decimal("0.75")}  # ½ ¼ ¾
_AND_A_PART = re.compile(r"and\s+(?:(?:a|one)\s+(?P<one>half|quarter)|(?P<three>three\s+quarters?))\b", re.I)
_HALF_A = re.compile(r"half\s+an?\b", re.I)


def _with_parts(text: str, toks: list[_Token]) -> list[_Token]:
    """The tokens with "आधा", a lone "सवा", "7½" and "four and a half" made into numbers."""
    out: list[_Token] = []
    marks = [_Token("word", m[0], m.start(), m.end(), "frac", _WRITTEN_PARTS[m[0]])
             for m in re.finditer("[\u00bc-\u00be]", text)]  # fmt: skip
    toks = sorted([*toks, *marks], key=lambda t: t.start)
    for k, t in enumerate(toks):
        if out and t.start < out[-1].end:
            continue  # inside "and a half"
        before = out[-1] if out and not text[out[-1].end : t.start].strip() else None
        after = toks[k + 1] if k + 1 < len(toks) and not text[t.end : toks[k + 1].start].strip() else None
        counted = before is not None and _is_number_word(before)
        part = _PARTS_OF_ONE.get(_fold(t.text)) if t.type == "word" else None
        if t in marks and counted:
            t = _Token("word", t.text, t.start, t.end, "plus", t.val)
        elif counted and t.cat == "and" and (m := _AND_A_PART.match(text, t.start)):
            val = Decimal("0.75") if m["three"] else Decimal("0.5" if m["one"].lower() == "half" else "0.25")
            t = _Token("word", m[0], m.start(), m.end(), "plus", val)
        elif t.type == "word" and (m := _HALF_A.match(text, t.start)) and k + 2 < len(toks):
            if toks[k + 2].cat in ("hundred", "scale"):  # half a million
                t = _Token("word", m[0], m.start(), m.end(), "frac", Decimal("0.5"))
        elif counted and t.type == "word" and _fold(t.text) in _BILLION:
            t = _Token("word", t.text, t.start, t.end, "scale", 10**9)
        elif part is not None and not counted:  # "दो पाव" is not a quarter
            goes_on = after is not None and (
                after.cat == "oclock"
                or (t.cat == "mod" and _is_number_word(after))
                or (after.type == "word" and not after.cat and _like_a_number(after.text))
            )
            if not goes_on:
                t = _Token("word", t.text, t.start, t.end, "frac", part)
        out.append(t)
    return out


# Words that may stand between an amount and "रुपये" without being part of the number.
_BEFORE_CURRENCY = {
    _fold(w)
    for w in (
        "का के की चा ची चे च्या ના ની નો નું only more indian सिर्फ़ मात्र और आणखी વધુ अधिक जास्त भारतीय"
    ).split()
}


_AND = {_fold(w) for w in "और तथा आणि व અને".split()}  # between the rupees and the paise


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


def _items(text: str, spelled_out: bool = False, parts: bool = False) -> list[_Item]:
    """spelled_out: the wanted value has letters, so lower and title case words may spell them.
    parts: read a lone "आधा" or "सवा" and "four and a half" as numbers (amounts and quantities)."""
    toks = _with_parts(text, _tokens(text)) if parts else _tokens(text)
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
    # times: the hour as said and where, then "am", "pm" or a part of the day beside it and where
    clock: tuple[int, int, str | int | None, int] | None = None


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
        if cat(k + 1) == "paise":  # "649.90 पैसे" is how 649 rupees 90 paise is written down
            value = it.val / 100 if it.val == int(it.val) else it.val
            end, marked = items[k + 1].end, True
            if cat(k - 1) == "rupee" and cat(k + 2) == "unit" and items[k + 2].val < 100:
                if cat(k + 3) not in _COUNTED:  # "रुपये 649 पैसे 90"
                    value, end = it.val + items[k + 2].val / 100, items[k + 2].end
                    used.add(k + 2)
        elif marked:
            joined = nxt < len(items) and (cat(nxt) == "and" or _fold(items[nxt].text) in _AND)
            p = nxt + 1 if joined else nxt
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
        if text[items[k].end : items[k + 1].start].strip(" -"):  # "January 19, 20 27"
            return None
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
        return 0 if hour == 12 else hour if hour <= 4 else hour + 12  # रात चार बजे is 04:00
    return hour


_PART_SKIP = {"in", "the", "at", "this", "को"}
_BEFORE_TIME = {"at", "by", "before", "after", "from", "until", "till"}


# "9:15", "9.15" and "915". The last two are times only beside a word that says so.
_WRITTEN_TIME = re.compile(r"(\d{1,2})[:.]?(\d{2})")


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

    def part_after(k: int) -> int | None:
        """Index of the part of the day that follows item k, over "in the"."""
        for j in range(k + 1, min(k + 5, n)):
            if gap(j):
                return None
            if cat(j) == "part":
                return j
            if word(j) not in _PART_SKIP:
                return None
        return None

    def could_be_time(k: int) -> bool:
        """Whether "9.15" or "915" at item k may be a time, not an amount or a code."""
        if cat(k + 1) in ("oclock", "ampm") and (loose or "." in items[k].text):
            return True
        if not loose or cat(k - 1) == "rupee" or cat(k + 1) in _COUNTED - {"minute"}:
            return False
        return "." in items[k].text or part_after(k) is not None

    def counts_from(k: int) -> bool:
        """Whether item k is the "before" of "पाँच बजे दस मिनट पहले". After a comma it is not."""
        return k < n and not gap(k) and _fold(items[k].text) in _AFTER_LINK

    def garbled_past(k: int) -> bool:
        """"સવારે 8 વાડીને 55 મિનિટે": an unknown word where વાગીને belongs, in what can only be a time."""
        m = whole(k + 2, 1, 59)
        if cat(k - 1) != "part" or cat(k + 1) or m is None or whole(k, 1, 12) is None:
            return False
        if cat(k + 3) != "minute" and not (cat(k + 3) == "oclock" and m > 12):
            return False
        link = _fold(items[k + 1].text)
        if len(link) < 3 or link in _AFTER_MOMENT | _LINKS | _AFTER_LINK:
            return False
        if any(map(gap, range(k + 1, k + 4))):
            return False
        return not counts_from(k + 4)

    k = 0
    while k < n:
        it = items[k]
        hour = minute = None
        first, last, cue = k, k, False
        written = _WRITTEN_TIME.fullmatch(it.text) if it.cat in ("time", "unit") else None
        if written and (it.cat == "time" or could_be_time(k)):
            h, m = int(written[1]), int(written[2])
            if h < 24 and m < 60 and (h < 13 or not it.text.isdecimal()):  # 2027 is a year
                hour, minute = h, m
                cue = it.cat == "time" or cat(k + 1) in ("oclock", "ampm") or word(k - 1) in _BEFORE_TIME
                cue = cue or (it.text.count(".") == 1 and _after_moment(text, items, k) == "word")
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
            elif loose and garbled_past(k):
                hour, minute, last, cue = int(it.val), int(items[k + 2].val), k + 2, True
            elif cat(k + 1) == "oclock":
                hour, minute, last, cue = int(it.val), 0, k + 1, True
                # "बारह बजे पचपन मिनट": the minutes after the clock word, unless they count from that hour
                m = whole(k + 2, 0, 59)
                ends = ("minute", "oclock") if loose and m is not None and m > 12 else ("minute",)
                if m is not None and cat(k + 3) in ends and not gap(k + 2) and not gap(k + 3):
                    if not counts_from(k + 4):
                        minute, last = m, k + 3
            else:
                m = whole(k + 1, 0, 59)
                zero = m is not None and items[k + 1].text[:1] in "0०૦" and len(items[k + 1].text) == 2
                # "9-15 p.m." is a time; "10-12 बजे" is two
                dash = loose and m is not None and gap(k + 1) == "-" and (m == 0 or m > 12 or zero)
                if zero:
                    last = k + 1
                elif m is not None and m < 10:
                    # "five oh five": the zero is said
                    if m == 0 and whole(k + 2, 1, 9) is not None:
                        m, last = whole(k + 2, 1, 9), k + 2
                    else:
                        m = None
                elif m is not None:
                    last = k + 1
                if m is not None and (dash or not gap(k + 1)):
                    hour, minute = int(it.val), m
                    cue = (loose and not dash) or word(k - 1) in _BEFORE_TIME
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
        part_at = -1
        start, end = items[first].start, items[last].end
        if cat(last + 1) == "ampm":
            ampm, end, cue = items[last + 1].val, items[last + 1].end, True
            part_at = items[last + 1].start
        else:
            for j in range(first - 1, max(first - 4, -1), -1):
                if cat(j) == "part":
                    if out and out[-1].clock[3] == items[j].start and part_after(last) is not None:
                        break  # "eleven in the morning to two in the afternoon": each has its own
                    part, start = items[j].val, items[j].start
                    part_at = start
                    break
                if cat(j) in ("unit", "oclock", "time"):
                    break
            if part is None and (j := part_after(last)) is not None:
                part, end = items[j].val, items[j].end
                part_at = items[j].start
        if cue or part is not None:
            known = bool(ampm) or part is not None or hour >= 13 or hour == 0
            value = (_resolve(hour, part, ampm), minute, known)
            clock = (hour, items[first].start, ampm or part, part_at)
            out.append(_Found(value, start, end, True, clock))
            k = last + 1
        else:
            k += 1
    return out


# ---------------------------------------------------------------- find_entities


def _decimal(v: Decimal) -> str:
    s = format(v, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def _money_value(v: Decimal) -> str:
    if v == int(v):
        return str(int(v))
    return f"{v:.2f}" if v == round(v, 2) else _decimal(v)  # ₹96.725 a litre is not 96 rupees 72


def _money_as_rupees(text: str) -> tuple[str, list[tuple[int, int]]]:
    """`text` with its dollars and cents respelled as rupees and paise at the same length, and where they are.
    A text with no dollars is left alone: "cent" is then not money."""
    if not _DOLLAR.search(text):
        return text, []
    text = re.sub(r"\b(per )cent\b", r"\1sent", text, flags=re.I)  # "10 per cent" is not money
    return _dollars_as_rupees(text), [m.span() for form in (_DOLLAR, _CENT) for m in form.finditer(text)]


def find_entities(text: str, language: str) -> list[Entity]:
    """Amounts, dates, times, phone numbers, codes and quantities, in text order.

    Names and addresses are not found: that needs more than word lists. `language` is accepted for the
    contract; digits and number words of all four languages are read whatever it is. The value of an amount is
    the number alone, in dollars too: the currency is in the text it covers.
    """
    pairs = ranges.find_ranges(text, language)
    text, foreign = _money_as_rupees(text)
    items = _items(text)
    out: list[Entity] = []

    def free(a: int, b: int) -> bool:
        return all(b <= e.char_start or a >= e.char_end for e in out)

    def add(kind: str, value: str, a: int, b: int) -> None:
        if free(a, b):
            out.append(Entity(kind, value, a, b))

    for r in pairs:  # "10-12 बजे", "10-12 January": two hours, two days
        if r.kind in ("time", "date"):
            add(r.kind, r.low, r.start, r.low_end)
            add(r.kind, r.high, r.high_start, r.end)
    for d in _dates(text, items):
        y, m, day = d.value
        add("date", f"{y:04d}-{m:02d}-{day:02d}", d.start, d.end)
    for t in _times(text, items):
        add("time", f"{t.value[0]:02d}:{t.value[1]:02d}", t.start, t.end)
    for r in pairs:  # "₹1-2 lakh" is 100000 and 200000, "10-12 people" is not the code 1012
        if r.kind in ("amount", "quantity") and free(r.start, r.end):
            write = _money_value if r.kind == "amount" else _decimal
            add(r.kind, write(Decimal(r.low)), r.start, r.low_end)
            add(r.kind, write(Decimal(r.high)), r.high_start, r.end)
    for a in _amounts(text, items):
        if a.marked:
            end = next((e for s, e in foreign if s < a.end <= e), a.end)  # "रु" stands for all of "dollars"
            if text[a.start] == "₹" == text[a.end - 1] and re.match(r"\s*\d", text[a.end :]):
                end = a.start + len(text[a.start : a.end - 1].rstrip(" ,-\u2013"))  # the sign of the next one
            add("amount", _money_value(a.value), a.start, end)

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


# A transcript often joins the honorific after a name to it: "सोनटक्केजी". Needs native review.
_HONORIFICS = ("जी", "જી", "ji", "jee", "साहब", "साहेब", "સાહેબ", "sahab", "saheb")
# Names that end in those letters themselves: taking them off would turn Shivaji into Shiva.
# Compared without their a's, since रामजी may be read Ramji or Ramaji.
_NOT_HONORIFIC = frozenset(
    _keys(n)[0].replace("a", "") for n in (
        "Shivaji Balaji Sambhaji Tanaji Netaji Santaji Banerji Bannerji Mukherji Chatterji Ramji "
        "Lalji Kanji Devji Premji Velji Hirji Ravji Dhanji Khimji Nanji Morarji Framji Jamshedji Pherozji "
        "Shamji Shyamji Bhimji Karamji Valji Naji Raji Haji Gurji"
    ).split()
)


def _without_honorific(word: str) -> str | None:
    """The word less an honorific written onto its end, or None if it has none or is a name as it stands."""
    low = word.casefold()
    end = next((h for h in _HONORIFICS if low.endswith(h)), None)
    if end is None or len(word) < len(end) + 2 or _keys(word)[0].replace("a", "") in _NOT_HONORIFIC:
        return None
    return word[: -len(end)]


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
                wanted, words = "".join(want[i : i + a]), [g[0] for g in got[j : j + b]]
                s = name_similarity(wanted, "".join(words))
                if i + a == len(want) and (bare := _without_honorific(words[-1])):  # after the last word only
                    s = max(s, name_similarity(wanted, "".join([*words[:-1], bare])))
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
    for i, (a, b) in enumerate(zip(want, want[1:], strict=False)):  # बाजार पेठ heard as बाजारपेठ
        if not a.number and not b.number and not (places[i] and places[i + 1]):
            one = [k for k, g in enumerate(got) if not g.number]
            one = [k for k in one if name_similarity(a.text + b.text, got[k].text) >= NAME_THRESHOLD]
            places[i], places[i + 1] = places[i] + one, places[i + 1] + one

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


# ---------------------------------------------------------------- one matcher for each kind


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
        whole = "".join(i.chars for i in run)
        # the value said twice with nothing between: both sayings are whole and alike
        twice = len(want) >= 4 and any(whole == a + b for a in forms for b in forms)
        for p in range(len(run)):
            got = ""
            for q in range(p, len(run)):
                got += run[q].chars
                if len(got) > longest:
                    break
                if got not in forms:
                    continue
                around = [run[x] for x in (p - 1, q + 1) if 0 <= x < len(run)]
                extends = not twice and any(
                    not a.soft and (a.chars.isdigit() or (not phone and len(a.chars) == 1)) for a in around
                )
                if not extends:
                    return Match(True, _span_text(heard, run[p], run[q]), 1.0, "character sequence")
    options = [("".join(i.chars for i in r), _span_text(heard, r[0], r[-1])) for r in runs]
    return _closest(want, options, "different characters")


_RANGE_WORDS = _word_set("to से ते થી")


def _ranges_heard(text: str, items: list[_Item]) -> list[tuple[_Found, _Found]]:
    """The two numbers of each range said: "one to two lakh rupees", "₹500-700". A magnitude on the second
    alone counts for the first. The larger may come first, within ten times: "₹700-500"."""
    out = []
    for k, low in enumerate(items):
        h = next((j for j in range(k + 1, min(k + 4, len(items))) if items[j].cat == "unit"), None)
        if low.cat != "unit" or h is None:
            continue
        high, between = items[h], items[k + 1 : h]
        words = [it for it in between if _fold(it.text) in _RANGE_WORDS]
        gap = text[low.end : high.start]
        for it in between:
            gap = gap.replace(it.text, "", 1)
        if len(words) + sum(it.cat == "rupee" for it in between) != len(between) or len(words) > 1:
            continue
        if gap.strip() not in (("",) if words else ("-", "\u2013")):
            continue
        value = low.val
        said, own = ([t.val if t.cat == "scale" else 0 for t in _tokens(it.text)] for it in (high, low))
        scales, own = [s for s in said if s], [s for s in own if s]
        # "one to two lakh crore", "one thousand to two thousand crore": the last ones count for both. Not
        # "one to one crore twenty lakh", where they stand apart.
        if scales[: len(own)] == own and said[len(said) - len(scales) :] == scales:
            shared = prod(scales[len(own) :])
            # "two to one lakh", but "6-5 लाख" is how a recogniser wrote six and a half
            falls = bool(words) and high.val < value * shared <= 10 * high.val
            value = value * shared if value * shared < high.val or falls else value
        # "₹700-500", "seven hundred to five hundred rupees", but not "seven hundred rupees to 500 people"
        one_unit = len(words) == len(between)
        one_unit = one_unit and (not words or (h + 1 < len(items) and items[h + 1].cat == "rupee"))
        if value < high.val or (one_unit and high.val < value <= 10 * high.val):
            out.append((_Found(value, low.start, low.end), _Found(high.val, high.start, high.end)))
    return out


def _before_range(text: str, items: list[_Item], at: int) -> _Item | None:
    """The first number of a range whose second one starts at `at`: "ten" of "ten to twelve o'clock"."""
    h = next((k for k, it in enumerate(items) if it.start == at), 0)
    j = h - 2 if h > 1 and _fold(items[h - 1].text) in _RANGE_WORDS else h - 1
    if j < 0 or items[j].cat not in ("unit", "ordinal") or items[j].val != int(items[j].val):
        return None
    gap = text[items[j].end : at].strip()
    return items[j] if gap in (["-", "\u2013"] if j == h - 1 else [items[h - 1].text]) else None


def _with_first_hours(text: str, items: list[_Item], times: list[_Found]) -> list[_Found]:
    """The times, and the first hour of "ten to twelve o'clock" and "ten to eleven thirty", which has no clock
    word of its own. Its half of the day is the second's: the last such hour before it. "Twenty to seven" is
    not a range of hours."""
    out = list(times)
    for f in times:
        first = _before_range(text, items, f.clock[1])
        if first is None or any(t.clock[1] == first.start for t in times):
            continue
        hour, high, known = int(first.val), *f.value[::2]
        if hour < 1 or (hour > 12 and hour >= f.clock[0]):
            continue
        clock = (hour, first.start, None, -1)
        if known and hour <= 12:
            hour = (high - ((high - hour) % 12 or (0 if f.value[1] else 12))) % 24  # "ten to ten thirty"
            clock = (int(first.val), first.start, "am" if hour < 12 else "pm", f.clock[3])
        out.append(_Found((hour, 0, known), first.start, first.end, True, clock))
    return out


def _with_first_days(text: str, items: list[_Item], dates: list[_Found]) -> list[_Found]:
    """The dates, and the first day of "tenth to twelfth January"."""
    out = list(dates)
    for f in dates:
        first = _before_range(text, items, f.start) if f.value[2] else None
        if first is not None and 0 < first.val < f.value[2]:
            out.append(_Found((*f.value[:2], int(first.val)), first.start, f.end, True))
    return out


def _match_number(kind: str, value: str, heard: str) -> Match:
    want = Decimal(value.replace(",", ""))
    items = _items(heard, parts=True)
    found = _amounts(heard, items)
    if kind == "amount":
        marked = [f for f in found if f.marked]
        for ends in _ranges_heard(heard, items):  # money on one end of a range is money on both
            beside = [next((f for f in marked if f.start <= e.start < f.end), None) for e in ends]
            if any(beside):
                if beside[0] and beside[0].value < ends[0].value:  # "₹1-2 lakh" does not say one rupee
                    marked.remove(beside[0])
                    beside[0] = None
                marked += [e for e, f in zip(ends, beside, strict=True) if f is None]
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
        found += [low for low, _ in _ranges_heard(heard, items)]
    for f in found:
        if f.value == want:
            return Match(True, heard[f.start : f.end], 1.0, "number")
    options = [(_decimal(f.value), heard[f.start : f.end]) for f in found]
    return _closest(_decimal(want), options, "different number" if found else "no number")


def _match_date(value: str, heard: str) -> Match:
    y, m, d = (int(x) for x in value.split("-"))
    best = Match(False, None, 0.0, "no date")
    items = _items(heard)
    for f in _with_first_days(heard, items, _dates(heard, items, loose=True)):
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
    text = _time_text(heard)
    best = Match(False, None, 0.0, "no time")
    loose = None
    items = _items(text)
    for f in _with_first_hours(text, items, _times(text, items, loose=True)):
        h, mi, known = f.value
        said = _original(heard, text, f.start, f.end)
        if (h, mi) == (hour, minute):
            return Match(True, said, 1.0, "24h" if known else "same clock reading")
        if not known and mi == minute and h % 12 == hour % 12:
            loose = Match(True, said, 0.9, "12h without part of day")
        else:
            best = Match(False, said, 0.5 if mi == minute or h % 12 == hour % 12 else 0.0, "different time")
    return loose or best


# ---------------------------------------------------------------- strict matching

# How strict mode reports a value whose vital half was not said, so that these can be counted.
HALF_OF_DAY_MISSING = "half of day missing"
OTHER_HALF_OF_DAY = "other half of day"
MONTH_NOT_NAMED = "month not named"
DAY_MONTH_SWAPPED = "day and month swapped"
OTHER_CURRENCY = "other currency"
SAID_TWO_WAYS = "first saying differs"  # both modes: a phone number or code repeated with another character

_GREETINGS = _word_set("good happy गुड शुभ ગુડ શુભ")  # "Good evening" does not say when a delivery comes
_INDIC_WORD = re.compile(
    r"[\u0900-\u0963\u0970-\u097f\u200c\u200d]+|[\u0a80-\u0ae5\u0af0-\u0aff\u200c\u200d]+"
)


@lru_cache
def _letter_names() -> dict[str, str]:
    return {_fold(w): letter for letter, names in _LETTER_NAMES.items() for w in names.split()}


def _letters_joined(key: str) -> str | None:
    """"KB" for केबी: a word made of nothing but letter names."""
    if not key:
        return ""
    for name, letter in _letter_names().items():
        if key.startswith(name) and (rest := _letters_joined(key[len(name) :])) is not None:
            return letter + rest
    return None


def _code_text(text: str) -> str:
    """`text` with केबी written as KB, padded to the same length so that offsets hold for the original."""

    def new(m: re.Match) -> str:
        key = _fold(m[0])
        letters = None if _lookup(key) else _letters_joined(key)
        return letters.ljust(len(m[0])) if letters and len(letters) > 1 else m[0]

    return _INDIC_WORD.sub(new, text)


def _original(heard: str, respelled: str, start: int, end: int) -> str:
    """The transcript's own words at start to end of a respelled copy, with the whole of the last one."""
    padding = len(respelled) - len(respelled[end:].lstrip(" "))
    return heard[start:end] + heard[end:padding].rstrip()


def _as_written(found: Match, respelled: str, heard: str) -> Match:
    """The match with the words of the transcript itself in place of the respelled ones."""
    at = respelled.find(found.heard) if found.heard else -1
    if at < 0:
        return found
    said = _original(heard, respelled, at, at + len(found.heard))
    return Match(found.found, said, found.score, found.how)


_ENDING_AFTER_PM = "(?:ला|च्या|पर्यंत|नंतर|को|તક|સુધી|ના|થી|ને|એ|ે)?"
_AMPM_FORMS = [
    re.compile(r"(?<![A-Za-z])(?P<half>[AaPp])(?:\.\s?[Mm]\b\.?|\s?[Mm](?![A-Za-z]))"),
    re.compile(rf"(?<![\u0900-\u0aff])(?P<half>ए|पी|पि|એ|પી|પિ)[\s.]*(?:एम|એમ)\.?{_ENDING_AFTER_PM}(?![\u0900-\u0aff])"),
]
# The hours each word for a half or a part of the day can go with. No set holds an hour and the one 12 later.
_HOURS_OF: dict[object, frozenset[int]] = {
    "am": frozenset(range(12)),
    "pm": frozenset(range(12, 24)),
    0: frozenset(range(12)),  # morning
    1: frozenset(range(11, 19)),  # afternoon
    2: frozenset(range(15, 24)),  # evening
    3: frozenset([*range(18, 24), *range(6)]),  # night
}


def _time_text(heard: str) -> str:
    """The transcript respelled for times, at the same length: AM and PM as "am" and "pm", no greetings."""
    text = heard
    for form in _AMPM_FORMS:
        text = form.sub(lambda m: ("am" if m["half"] in "Aaएએ" else "pm").ljust(len(m[0])), text)
    text = re.sub(r"\b[Oo] (?=[Cc]lock\b)", "o'", text)
    text = re.sub(r"(?<![A-Za-z'\u2019])[Oo](?![A-Za-z'\u2019])", "0", text)  # four o five
    apart = r"(?<![\u0900-\u097f])(?:बज़?|वज़?) कर(?![\u0900-\u097f])"
    text = re.sub(apart, lambda m: "बजकर".ljust(len(m[0])), text)
    toks = _tokens(text)
    for a, b in zip(toks, toks[1:], strict=False):
        if b.cat == "part" and _fold(a.text) in _GREETINGS and not text[a.end : b.start].strip(" -"):
            text = text[: a.start] + " " * (b.end - a.start) + text[b.end :]
    return text


def _match_time_strict(value: str, heard: str) -> Match:
    """The clock time and its half of the day must both be said.

    The half is known from a 24-hour form, from AM or PM or a part of the day beside the time, or else from
    the nearest one in the same sentence, first of those that do not stand beside another time.
    """
    hour, minute = (int(x) for x in value.split(":"))
    text = _time_text(heard)
    items = _items(text)
    times = _with_first_hours(text, items, _times(text, items, loose=True))
    ends = [m.end() for m in _SENTENCE.finditer(text)]

    def sentence(at: int) -> int:
        return bisect_right(ends, at)

    taken = {f.clock[3] for f in times if f.clock[2] is not None}
    parts = [(it.start, it.val) for it in items if it.cat == "part" or it.start in taken]
    misses = [Match(False, None, 0.0, "no time")]
    for f in times:
        said, (h, at, own, own_at) = _original(heard, text, f.start, f.end), f.clock
        if f.value[1] != minute or h % 12 != hour % 12:
            near = f.value[1] == minute or h % 12 == hour % 12
            misses.append(Match(False, said, 0.4 if near else 0.0, "different time"))
            continue
        if h >= 13 or h == 0:
            if h == hour:
                return Match(True, said, 1.0, "24h")
            misses.append(Match(False, said, 0.5, OTHER_HALF_OF_DAY))
            continue
        if own is None or sentence(own_at) != sentence(at):
            here = [p for p in parts if sentence(p[0]) == sentence(at)]
            here = [p for p in here if p[0] not in taken] or here
            own = min(here, key=lambda p: abs(p[0] - at))[1] if here else None
        if own is None:
            misses.append(Match(False, said, 0.9, HALF_OF_DAY_MISSING))
        elif hour in _HOURS_OF[own]:
            return Match(True, said, 1.0, "half of day said")
        else:
            misses.append(Match(False, said, 0.5, OTHER_HALF_OF_DAY))
    return max(misses, key=lambda m: m.score)


def _match_date_strict(value: str, heard: str) -> Match:
    """The month must be named, beside the right day. Digits alone (नौ एक दो हज़ार सत्ताईस, 09/01/2027) do not
    count.

    A year in `value` must be said, as in the default mode: "nine January" for 2027-01-09 is "year missing".
    """
    y, m, d = (int(x) for x in value.split("-"))
    items = _items(heard)
    months = [it.start for it in items if it.cat == "month"]
    best = Match(False, None, 0.0, "no date")
    for f in _with_first_days(heard, items, _dates(heard, items, loose=True)):
        hy, hm, hd = f.value
        said = heard[f.start : f.end]
        named = any(f.start <= at < f.end for at in months)
        parts = [(m, hm)] + ([(d, hd)] if d else []) + ([(y, hy)] if y else [])
        score = sum(a == b for a, b in parts) / len(parts)
        if score == 1 and named:
            return Match(True, said, 1.0, "month named")
        if score == 1:
            score, how = 0.9, MONTH_NOT_NAMED
        elif d and (hm, hd) == (d, m) and m != d:
            how = DAY_MONTH_SWAPPED
        else:
            how = "year missing" if y and not hy else "day missing" if d and not hd else "different date"
        if score >= best.score:
            best = Match(False, said, round(score, 3), how)
    return best


_OTHER_CURRENCY = (
    r"(?:(?:u\.?s\.?|american|यूएस|अमेरिकी|યુએસ|અમેરિકન)\s*)?"
    r"(?:[$€£]|dollar|usd|euros?\b|pounds?\b|cents?\b|डॉलर|डालर|डोलर|यूरो|युरो|पाउंड|पाउंड्स|पौंड|सेंट"
    r"|ડોલર|ડૉલર|યુરો|પાઉન્ડ|સેન્ટ)"
)
_CURRENCY_AFTER = re.compile(rf"[\s\-]*{_OTHER_CURRENCY}", re.I)
_CURRENCY_BEFORE = re.compile(r"(?:[$€£]|\b(?:usd|dollars?|euros?))\s*$", re.I)


_COUNTRY = r"(?:(?:\bu\.?s\.?|\bamerican|यूएस|अमेरिकी|अमेरिकन|યુએસ|અમેરિકન)\s*)?"
_DOLLAR = re.compile(
    rf"{_COUNTRY}(?:\$|\bdollars?\b|\busd(?![a-z])"
    r"|(?:डॉलर|डालर|डोलर|ડોલર|ડૉલર)[\u0900-\u0963\u0a80-\u0ae5]*)",
    re.I,
)
_CENT = re.compile(
    r"\bcents?\b|(?<![\u0900-\u0aff])(?:सेंट्स|सेंट|सेन्ट्स|सेन्ट|સેન્ટ્સ|સેન્ટ|સેંટ્સ|સેંટ)(?![\u0900-\u0aff])", re.I
)
_IN_DOLLARS = re.compile(r"\s*(?:US\s*)?(?:\$|USD\b)\s*", re.I)


def _dollars_as_rupees(text: str) -> str:
    """`text` with dollars and cents written as rupees and paise, at the same length, so that they are read
    by the same rules."""
    text = _DOLLAR.sub(lambda m: ("₹" if m[0].endswith("$") else "रु").ljust(len(m[0])), text)
    return _CENT.sub(lambda m: "पैसे".ljust(len(m[0])), text)


def _match_dollars(value: str, heard: str) -> Match:
    """The amount in dollars and cents, or with no currency said."""
    respelled = _dollars_as_rupees(heard)
    return _as_written(_match_number("amount", value, respelled), respelled, heard)


def _match_amount(value: str, heard: str, strict: bool) -> Match:
    """`value` is in rupees, or in dollars when it starts with "$" or "USD". Only strict mode tells the two
    apart."""
    wanted = _IN_DOLLARS.match(value)
    number = value[wanted.end() :] if wanted else value
    # "60 rupees 15 cents" is not dollars, and stays the miss it has always been
    rupees = [f for f in _amounts(heard, _items(heard, parts=True)) if f.marked]
    if not strict:
        if rupees and not wanted:
            return _match_number("amount", number, heard)
        return _match_dollars(number, heard)
    if not wanted:
        found = _match_amount_strict(number, heard)
        if not found.found and not rupees and _CENT.search(heard):
            other = _match_dollars(number, heard)
            if other.found:
                return Match(False, other.heard, 0.9, OTHER_CURRENCY)
        return found
    text = heard
    for f in rupees:
        text = text[: f.start] + "x" * (f.end - f.start) + text[f.end :]
    found = _match_dollars(number, text)
    if not found.found:
        for f in rupees:
            if f.value == Decimal(number.replace(",", "")):
                return Match(False, heard[f.start : f.end], 0.9, OTHER_CURRENCY)
    return found


def _match_amount_strict(value: str, heard: str) -> Match:
    """As the default mode, but an amount said in dollars is not one in rupees."""
    text = heard
    foreign = [
        f for f in _amounts(text, _items(text))
        if _CURRENCY_AFTER.match(text, f.end) or _CURRENCY_BEFORE.search(text[: f.start])
    ]
    for f in foreign:
        text = text[: f.start] + "x" * (f.end - f.start) + text[f.end :]
    found = _match_number("amount", value, text)
    if not found.found and any(f.value == Decimal(value.replace(",", "")) for f in foreign):
        f = next(f for f in foreign if f.value == Decimal(value.replace(",", "")))
        return Match(False, heard[f.start : f.end], 0.9, OTHER_CURRENCY)
    return found


def _match_said(want: str, heard: str, phone: bool) -> Match:
    """A phone number or code, whose letters may be written as one word and whose zeros as the letter O."""
    text = heard if phone else _code_text(heard)
    found = _match_chars(want, text, phone)
    if not found.found and "0" in want:
        alone = r"(?<![A-Za-z'\u2019])[Oo]+(?![A-Za-z'\u2019])"
        zeros = re.sub(rf"{alone}|[Oo]+(?=\d)|(?<=\d)[Oo]+(?![a-z])", lambda m: "0" * len(m[0]), text)
        if zeros != text and (again := _match_chars(want, zeros, phone)).found:
            return _as_written(again, zeros, heard)
    return _as_written(found, text, heard)


# What introduces the second saying of a phone number or code. Needs native review.
_AGAIN = re.compile(
    r"(?<![A-Za-z])(?:(?:I|I['\u2019]ll|let me|I will)\s+)?repeat(?:ing)?(?![A-Za-z])|\bonce (?:more|again)\b"
    r"|(?<![\u0900-\u0aff])(?:फिर\s?से|दोबारा|दुबारा|पुन्हा(?:\s?एकदा)?|परत\s?एकदा|ફરી\s?થી|ફરી(?:\s?એક\s?વાર)?)"
    r"(?![\u0900-\u0aff])",
    re.I,
)


def _match_code(value: str, heard: str, phone: bool) -> Match:
    """A phone number or code. Written separators in `value` do not count, and saying it twice is saying it.

    When it is said twice the first saying decides: a right one is enough, and a first saying of the same
    length with some characters wrong is a contradiction, not a match. One that is cut short is not.
    """
    want = "".join(c for c in value if c.isalnum()) or value
    text = _AGAIN.sub(lambda m: "से".ljust(len(m[0])), heard)  # an ordinary word: the "I" is not a letter
    found = _as_written(_match_said(want, text, phone), text, heard)
    again = _AGAIN.search(heard) if found.found else None
    if again and not _match_said(want, (first := text[: again.start()]), phone).found:
        for run in _runs(first, _items(first, spelled_out=any(c.isalpha() for c in want))):
            got = "".join(i.chars for i in run)
            got = (_as_phone(got) or got) if phone else got
            alike = sum(a == b for a, b in zip(got, want, strict=False))
            if len(got) == len(want) and 2 * alike >= len(want):
                return Match(False, heard[run[0].start : run[-1].end], 0.9, SAID_TWO_WAYS)
    return found


# ---------------------------------------------------------------- match


def match(kind: str, value: str, heard_text: str, language: str, *, strict: bool = False) -> Match:
    """Does the transcript `heard_text` carry `value` (canonical, as SpanKind defines it)?

    strict=True asks what a listener could recover, by the rule in data/probe/findings.md. It is for scoring.
    - time: the half of the day must be said too: AM or PM, a part of the day in the same sentence, or a
      24-hour form. Otherwise `how` is "half of day missing", or "other half of day" for the wrong one.
    - date: the month must be named. Digits without it are "month not named"; a month-first reading that
      gives another date is "day and month swapped"; a year that is wanted but not said is "year missing".
    - amount: an amount in another currency is "other currency".
    - quantity, phone, code, name, address: no difference.

    An amount is in rupees unless `value` starts with "$" or "USD". Separators in a code are ignored.
    """
    kind = str(kind)
    if kind == "amount":
        return _match_amount(value, heard_text, strict)
    if kind == "quantity":
        return _match_number(kind, value, heard_text)
    if kind in ("phone", "code"):
        return _match_code(value.upper(), heard_text, kind == "phone")
    if kind == "date":
        return (_match_date_strict if strict else _match_date)(value, heard_text)
    if kind == "time":
        return (_match_time_strict if strict else _match_time)(value, heard_text)
    if kind == "name":
        return _match_name(value, heard_text)
    if kind == "address":
        return _match_address(value, heard_text)
    raise ValueError(f"unknown kind {kind!r}")
