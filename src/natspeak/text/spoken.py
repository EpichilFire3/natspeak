"""The single place that knows how to say a value in hi-IN, mr-IN, gu-IN and en-IN.

Input is the canonical value of a SpanKind (see contracts.models.SpanKind); output is words only.
Numbers use the Indian system (thousand, lakh, crore) in all four languages. In-house tables.
The Indic tables need a native speaker's check.
"""

from __future__ import annotations

import datetime as _dt
import re
from decimal import Decimal

NEEDS_NATIVE_REVIEW = True
MAX_NUMBER = 99_99_99_999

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

GU = """શૂન્ય એક બે ત્રણ ચાર પાંચ છ સાત આઠ નવ
દસ અગિયાર બાર તેર ચૌદ પંદર સોળ સત્તર અઢાર ઓગણીસ
વીસ એકવીસ બાવીસ ત્રેવીસ ચોવીસ પચ્ચીસ છવ્વીસ સત્તાવીસ અઠ્ઠાવીસ ઓગણત્રીસ
ત્રીસ એકત્રીસ બત્રીસ તેત્રીસ ચોત્રીસ પાંત્રીસ છત્રીસ સાડત્રીસ આડત્રીસ ઓગણચાલીસ
ચાલીસ એકતાલીસ બેતાલીસ તેતાલીસ ચુંમાલીસ પિસ્તાલીસ છેતાલીસ સુડતાલીસ અડતાલીસ ઓગણપચાસ
પચાસ એકાવન બાવન ત્રેપન ચોપન પંચાવન છપ્પન સત્તાવન અઠ્ઠાવન ઓગણસાઠ
સાઠ એકસઠ બાસઠ ત્રેસઠ ચોસઠ પાંસઠ છાસઠ સડસઠ અડસઠ અગણોસિત્તેર
સિત્તેર એકોતેર બોતેર તોતેર ચુમોતેર પંચોતેર છોતેર સિત્યોતેર ઇઠ્યોતેર ઓગણાએંસી
એંસી એક્યાસી બ્યાસી ત્યાસી ચોર્યાસી પંચાસી છ્યાસી સિત્યાસી અઠ્યાસી નેવ્યાસી
નેવું એકાણું બાણું ત્રાણું ચોરાણું પંચાણું છન્નું સત્તાણું અઠ્ઠાણું નવ્વાણું""".split()

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
EN = _ONES + [t if u == 0 else f"{t} {_ONES[u]}" for t in _TENS for u in range(10)]

TABLES = {"hi": HI, "mr": MR, "gu": GU, "en": EN}

# Marathi and Gujarati join the hundreds digit to the hundred word; some forms are irregular.
GU_HUNDREDS = "એકસો બસો ત્રણસો ચારસો પાંચસો છસો સાતસો આઠસો નવસો".split()
MR_HUNDREDS = "एकशे दोनशे तीनशे चारशे पाचशे सहाशे सातशे आठशे नऊशे".split()

MONTHS = {
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "mr": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर".split(),
    "gu": "જાન્યુઆરી ફેબ્રુઆરી માર્ચ એપ્રિલ મે જૂન જુલાઈ ઑગસ્ટ સપ્ટેમ્બર ઑક્ટોબર નવેમ્બર ડિસેમ્બર".split(),
    "en": (
        "January February March April May June July August September October November December"
    ).split(),
}

_ORDINAL_ONES = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
).split()
EN_ORDINALS = (
    _ORDINAL_ONES
    + [f"twenty {o}" for o in _ORDINAL_ONES[:9]]
    + ["thirtieth", "thirty first"]
)

WORDS = {
    "hi": {
        "hundred": "सौ",
        "thousand": "हज़ार",
        "lakh": "लाख",
        "crore": "करोड़",
        "point": "दशमलव",
        "%": "प्रतिशत",
        "₹": "रुपये",
        "$": "डॉलर",
        "rupee": "रुपया",
        "paisa": "पैसा",
        "paise": "पैसे",
        "plus": "प्लस",
    },
    "mr": {
        "hundred": "शे",
        "thousand": "हजार",
        "lakh": "लाख",
        "crore": "कोटी",
        "point": "पूर्णांक",
        "%": "टक्के",
        "₹": "रुपये",
        "$": "डॉलर",
        "rupee": "रुपया",
        "paisa": "पैसा",
        "paise": "पैसे",
        "plus": "प्लस",
    },
    "gu": {
        "hundred": "સો",
        "thousand": "હજાર",
        "lakh": "લાખ",
        "crore": "કરોડ",
        "point": "પોઇન્ટ",
        "%": "ટકા",
        "₹": "રૂપિયા",
        "$": "ડૉલર",
        "rupee": "રૂપિયો",
        "paisa": "પૈસો",
        "paise": "પૈસા",
        "plus": "પ્લસ",
    },
    "en": {
        "hundred": "hundred",
        "thousand": "thousand",
        "lakh": "lakh",
        "crore": "crore",
        "point": "point",
        "%": "percent",
        "₹": "rupees",
        "$": "dollars",
        "rupee": "rupee",
        "paisa": "paisa",
        "paise": "paise",
        "plus": "plus",
    },
}

# Parts of the day, by language: morning, afternoon, evening, night.
DAY_PARTS = {
    "hi": ("सुबह", "दोपहर", "शाम", "रात"),
    "mr": ("सकाळी", "दुपारी", "संध्याकाळी", "रात्री"),
    "gu": ("સવારે", "બપોરે", "સાંજે", "રાત્રે"),
    "en": ("in the morning", "in the afternoon", "in the evening", "at night"),
}
# quarter past, half past, quarter to, half past one, half past two,
# then "o'clock", the word between hour and minutes, and "minutes".
_CLOCK = {
    "hi": ("सवा", "साढ़े", "पौने", "डेढ़", "ढाई", "बजे", "बजकर", "मिनट"),
    "mr": ("सव्वा", "साडे", "पावणे", "दीड", "अडीच", "वाजता", "वाजून", "मिनिटे"),
    "gu": ("સવા", "સાડા", "પોણા", "દોઢ", "અઢી", "વાગ્યે", "વાગીને", "મિનિટે"),
}


def lang_code(language: str) -> str:
    """"hi-IN" -> "hi". Anything unknown reads as Hindi."""
    code = language.split("-")[0]
    return code if code in TABLES else "hi"


def cardinal(n: int, language: str, year: bool = False) -> str:
    """Cardinal number in words. year=True reads 1947 as a year ("nineteen forty seven")."""
    if not 0 <= n <= MAX_NUMBER:
        raise ValueError(f"cannot say {n}: the range is 0 to {MAX_NUMBER}")
    lang = lang_code(language)
    table, w = TABLES[lang], WORDS[lang]
    if n < 100:
        return table[n]
    if year and lang == "en" and (1100 <= n < 2000 or 2010 <= n < 2100):
        high, low = divmod(n, 100)
        tail = "hundred" if low == 0 else f"oh {table[low]}" if low < 10 else table[low]
        return f"{table[high]} {tail}"
    if year and 1100 <= n < 2000:
        high, low = divmod(n, 100)
        head = {"mr": f"{table[high]}शे", "gu": f"{table[high]}સો"}.get(lang, f"{table[high]} सौ")
        return f"{head} {table[low]}" if low else head
    parts: list[str] = []
    for size, key in ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand")):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{cardinal(q, language)} {w[key]}")
    hundreds, n = divmod(n, 100)
    if hundreds:
        if lang == "mr":
            # NEEDS_NATIVE_REVIEW: शंभर only stands alone; after हजार or लाख it is एकशे.
            alone = hundreds == 1 and n == 0 and not parts
            parts.append("शंभर" if alone else MR_HUNDREDS[hundreds - 1])
        elif lang == "gu":
            alone = hundreds == 1 and n == 0 and not parts
            parts.append("સો" if alone else GU_HUNDREDS[hundreds - 1])
        else:
            parts.append(f"{table[hundreds]} {w['hundred']}")
    if n:
        parts.append(f"and {table[n]}" if lang == "en" and parts else table[n])
    return " ".join(parts)


def number(value: str | int | Decimal, language: str) -> str:
    """A decimal string: the whole part as a cardinal, the fraction digit by digit."""
    lang = lang_code(language)
    whole, _, frac = str(value).replace(",", "").partition(".")
    n = int(whole or 0)
    out = cardinal(n, language) if n <= MAX_NUMBER else digits(whole, language)
    if frac:
        out += f" {WORDS[lang]['point']} " + " ".join(TABLES[lang][int(d)] for d in frac)
    return out


def _doubled(said: list[str]) -> str:
    """"eight eight" as "double eight", three alike as "triple eight", as Indian English reads numbers."""
    out, i = [], 0
    while i < len(said):
        n = 1
        while n < 3 and i + n < len(said) and said[i + n] == said[i]:
            n += 1
        out.append(said[i] if n == 1 else f"{'double' if n == 2 else 'triple'} {said[i]}")
        i += n
    return " ".join(out)


def digits(
    text: str,
    language: str,
    groups: list[int] | None = None,
    english: bool = False,
    doubles: bool = False,
) -> str:
    """Read digit by digit; letters are spelled in upper case. Separators in `text` are dropped.

    `groups` gives the group sizes, e.g. [5, 5] for a phone number; groups are separated by commas,
    which voices read as a short break. Characters left over form one more group. `english` says the digits
    in English words whatever the sentence's language; `doubles` says "double eight" within a group.
    """
    table = EN if english else TABLES[lang_code(language)]
    said = [table[int(c)] if c.isdigit() else c.upper() for c in text if c.isalnum()]
    out, pos = [], 0
    join = _doubled if doubles else " ".join
    for size in groups or []:
        if size <= 0:
            raise ValueError("group sizes must be positive")
        if pos < len(said):
            out.append(join(said[pos : pos + size]))
            pos += size
    if pos < len(said):
        out.append(join(said[pos:]))
    return ", ".join(out)


def amount(value: str | int | Decimal, language: str, style: str = "words") -> str:
    """Rupees and paise.

    style="digits" reads the rupees digit by digit, for a confirmation; "separated" puts a break after each
    scale word and before the paise; "english" says the whole amount in English words.
    """
    lang = lang_code(language)
    w = WORDS[lang]
    exact = Decimal(str(value).replace(",", ""))
    rupees = int(exact)
    paise = int((exact - rupees) * 100)
    if (exact - rupees) * 100 != paise:
        raise ValueError(f"amount {value} has more than two decimal places")
    if style not in ("words", "digits", "separated", "english"):
        raise ValueError(f"unknown amount style {style!r}")
    if style == "english":
        return amount(exact, "en-IN")
    parts = []
    if rupees or not paise:
        said = digits(str(rupees), language) if style == "digits" else cardinal(rupees, language)
        parts.append(f"{said} {w['rupee'] if rupees == 1 else w['₹']}")
    if paise:
        parts.append(f"{cardinal(paise, language)} {w['paisa'] if paise == 1 else w['paise']}")
    if style == "separated":
        scales = "|".join(w[k] for k in ("crore", "lakh", "thousand"))
        parts = [re.sub(rf"(?<!\S)({scales}) (?!{w['₹']}|{w['rupee']})", r"\1, ", p) for p in parts]
        return (", and " if lang == "en" else ", ").join(parts)
    return (" and " if lang == "en" else " ").join(parts)


def _date_parts(d: str | _dt.date) -> tuple[int, int, int]:
    if isinstance(d, _dt.date):
        return d.year, d.month, d.day
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", d)
    if not m or not 1 <= int(m[2]) <= 12 or int(m[3]) > 31:
        raise ValueError(f"not a canonical date: {d!r}")
    return int(m[1]), int(m[2]), int(m[3])


def date(
    d: str | _dt.date, language: str, with_year: bool = True, style: str = "words", grouped: bool = False
) -> str:
    """Day, month name, year. "00" for the day or "0000" for the year leaves that part out.

    style="words" says every part; "figures" keeps the month's name and writes day and year as numbers
    ("9 January 2027"); "long" is "ninth of January, two thousand and twenty seven" (English only, others
    read as "words"). `grouped` puts commas between day, month and year.
    """
    if style not in ("words", "figures", "long"):
        raise ValueError(f"unknown date style {style!r}")
    lang = lang_code(language)
    year, month, day = _date_parts(d)
    name = MONTHS[lang][month - 1]
    year = year if with_year else 0
    if style == "figures":
        return " ".join(str(x) for x in (day, name, year) if x)
    long = style == "long" and lang == "en"
    said = EN_ORDINALS[day - 1] if day and lang == "en" else TABLES[lang][day] if day else ""
    said_year = cardinal(year, language, year=not long) if year else ""
    if long:
        head = f"{said} of {name}" if said else name
        return f"{head}, {said_year}" if said_year else head
    return (", " if grouped else " ").join(x for x in (said, name, said_year) if x)


def _time_parts(t: str | _dt.time) -> tuple[int, int]:
    if isinstance(t, _dt.time):
        return t.hour, t.minute
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", t)
    if not m or int(m[1]) > 23 or int(m[2]) > 59:
        raise ValueError(f"not a canonical time: {t!r}")
    return int(m[1]), int(m[2])


def day_part(hour: int, language: str, style: str = "v1") -> str:
    """The word for the part of the day. Style v3 has its own hours (docs/natural-speech.md, "Settled")."""
    morning, afternoon, evening, night = DAY_PARTS[lang_code(language)]
    if style == "v3":
        if 5 <= hour < 12:
            return morning
        if 12 <= hour < 17:
            return afternoon
        return evening if 17 <= hour < 20 else night
    if 4 <= hour < 12:
        return morning
    if 12 <= hour < 16:
        return afternoon
    if 16 <= hour < 20:
        return evening
    return night


def clock_reading(hour: int, minute: int, language: str) -> tuple[str, str]:
    """(reading without its last word, last word) of an hour as written; used by normalize()."""
    lang = lang_code(language)
    table = TABLES[lang]
    if lang == "en":
        if minute == 0:
            return table[hour], "o'clock"
        if minute < 10:
            return f"{table[hour]} oh", table[minute]
        head, _, last = f"{table[hour]} {table[minute]}".rpartition(" ")
        return head, last
    _, _, _, _, _, at, past, minutes = _CLOCK[lang]
    if minute == 0:
        return table[hour], at
    return f"{table[hour]} {past} {table[minute]}", minutes


def clock(t: str | _dt.time, language: str, style: str = "plain", parts: str = "v1") -> str:
    """24h in; 12h phrasing out with the part of day.

    style="plain" says hours and minutes. style="colloquial" uses the quarter and half words
    (साढ़े पाँच, "half past five") where they apply. style="short" says hour then minutes with no word
    between (पाँच तीस बजे, "five thirty PM"). `parts` picks the hours of the parts of the day.
    """
    if style not in ("plain", "colloquial", "short"):
        raise ValueError(f"unknown clock style {style!r}")
    lang = lang_code(language)
    hour, minute = _time_parts(t)
    h12 = hour % 12 or 12
    part = day_part(hour, language, parts)
    table = TABLES[lang]
    nxt = h12 % 12 + 1
    core = None
    if style == "short":
        oh = "oh " if lang == "en" and 0 < minute < 10 else ""
        said = f" {oh}{table[minute]}" if minute else ""
        if lang == "en":
            return f"{table[h12]}{said} {'AM' if hour < 12 else 'PM'}"
        if minute >= 10:  # "पाँच पाँच बजे" would be heard as a stumble: below ten, the plain reading
            core = f"{table[h12]}{said} {_CLOCK[lang][5]}"
    elif style == "colloquial" and minute in (15, 30, 45):
        if lang == "en":
            core = (
                f"quarter past {table[h12]}"
                if minute == 15
                else f"half past {table[h12]}"
                if minute == 30
                else f"quarter to {table[nxt]}"
            )
        else:
            quarter, half, to, one_half, two_half, at, _, _ = _CLOCK[lang]
            if minute == 30 and h12 in (1, 2):
                said = one_half if h12 == 1 else two_half
            elif minute == 30:
                said = f"{half}{table[h12]}" if lang == "mr" else f"{half} {table[h12]}"
            else:
                said = f"{quarter} {table[h12]}" if minute == 15 else f"{to} {table[nxt]}"
            core = f"{said} {at}"
    if core is None:
        core = " ".join(clock_reading(h12, minute, language))
    return f"{core} {part}" if lang == "en" else f"{part} {core}"


def percent(x: str | int | float | Decimal, language: str) -> str:
    return f"{number(format(Decimal(str(x)), 'f'), language)} {WORDS[lang_code(language)]['%']}"


def say(kind: str, value: str, language: str, **style) -> str:
    """How to say the canonical value of a SpanKind."""
    kind = str(kind)
    if kind == "amount":
        return amount(value, language, **style)
    if kind == "date":
        return date(value, language, **style)
    if kind == "time":
        return clock(value, language, **style)
    if kind == "phone":
        if "groups" not in style:
            style["groups"] = {10: [5, 5], 12: [2, 5, 5]}.get(len(value))
        return digits(value, language, **style)
    if kind == "code":
        if "groups" not in style:
            style["groups"] = [3] * (len(value) // 3) if len(value) > 4 else None
        return digits(value, language, **style)
    if kind == "quantity":
        return number(value, language)
    if kind in ("name", "address"):
        if any(c.isdigit() for c in value):
            from .normalize import normalize

            return normalize(value, language, "v1").text
        return value
    raise ValueError(f"unknown kind {kind!r}")


# ---------------------------------------------------------------- other ways to say the same value


def regrouped(value: str, groups: list[int] | None) -> list[int]:
    """Another grouping of a phone number or code: 5-5 for ten digits, else pairs, else one at a time."""
    n = sum(c.isalnum() for c in value)
    if n == 10:
        return [3, 3, 4] if groups == [5, 5] else [5, 5]
    pairs = [2] * (n // 2) + [1] * (n % 2)
    return [1] * n if groups == pairs else pairs


def variants(
    kind: str, value: str, language: str, groups: list[int] | None = None
) -> list[tuple[str, list[int] | None]]:
    """(text, digit grouping) for every natural way to say a value, the first choice first, none twice.

    `natspeak.adapt` tries them in this order when a listener's recogniser misses the value. Each says the
    same value. `groups` is the grouping of the first form of a phone number or code. Needs native review.
    """
    kind, lang = str(kind), lang_code(language)
    out: list[tuple[str, list[int] | None]] = []
    if kind in ("phone", "code"):
        other = regrouped(value, groups)
        last = {"doubles": True} if lang == "en" else {"english": True}
        out = [
            (say(kind, value, language, groups=groups), groups),
            (say(kind, value, language, groups=other), other),
            (say(kind, value, language, groups=groups, **last), groups),
        ]
    elif kind == "date":
        styles = ["words", "long", "figures"] if lang == "en" else ["words", "figures"]
        out = [(date(value, language, style=s, grouped=True), None) for s in styles]
    elif kind == "time":
        out = [(clock(value, language, style=s), None) for s in ("plain", "colloquial", "short")]
    elif kind == "amount":
        styles = ["words", "separated"] + ([] if lang == "en" else ["english"])
        out = [(amount(value, language, style=s), None) for s in styles]
    elif kind == "quantity":
        out = [(number(value, language), None)]
        if lang != "en":
            out.append((number(value, "en-IN"), None))
    else:
        out = [(say(kind, value, language), None)]
    seen: set[str] = set()
    return [(t, g) for t, g in out if not (t in seen or seen.add(t))]
