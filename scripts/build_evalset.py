"""Write the larger evaluation set: data/evalset/{hi,mr,gu,en}.jsonl and its card, README.md.

    uv run --no-sync python scripts/build_evalset.py [--size small|middle|large] [--out data/evalset]

Free and offline. Same schema as data/bench (`voice_ai.bench.data.BenchItem`). The set is made of blocks:
a block is LINES lines a language, holding exactly PER_KIND values of each of the eight kinds. Small is one
block, middle two, large four. A smaller size is always the first lines of a larger one, so `--n` picks it.

Carrier sentences come from src/voice_ai/bench/templates.py, from the lines of data/bench and from lines the
listening pages have already played (HEARD); NEW holds the ones written for this set. Values are drawn
anew, with a quota for every written format. The tags of a line say what is in it:

    block:1            the block it belongs to
    shape:hi-b07       the carrier sentence
    0:amount:paise     the format of value 0; "range_low" and "range_high" are the two ends of one range
    voice:2  pace:1.0  the voice slot and vendor speed proposed in docs/eval-plan.md, the same for every arm
    date_swap          a date in digits that is also a valid date with day and month swapped
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from voice_ai.bench import data as bench
from voice_ai.bench.data import BenchItem, group_indian
from voice_ai.bench.templates import TEMPLATES
from voice_ai.contracts.models import SpanKind

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/evalset"
SEED = 20261228
LANGUAGES = bench.LANGUAGES
KINDS = tuple(k.value for k in SpanKind)
SIZES = {"small": 1, "middle": 2, "large": 4}  # in blocks
PER_KIND = 25  # values of a kind, a language, a block
LINES = 84  # lines a language, a block
TRIES = 30
MOST = 4  # lines of a block from one sentence
VOICES = 4
PACES = ("1.0", "0.7", "1.0", "1.3")  # half the lines at the vendor's own speed
MONTHS_EN = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

# ---- carrier sentences: {kind}, {kind:arg}. Quantity args are LOW:HIGH, with ":d" where a decimal is natural

# Sentences from the wording check (28 Dec, 32 of 32 yes) and the dictation pilot, put together in twos.
HEARD = {
    "hi-IN": [
        ("bill_payment",
         "आपका बिजली का बिल {amount} है, कृपया समय पर "
         "भुगतान करें। मदद के लिए {phone} पर कॉल करें।"),
        ("kyc_reference",
         "आपकी शिकायत दर्ज हो गई है। शिकायत संख्या {code:ref} "
         "है, इसे संभालकर रखें। मदद के लिए {phone} पर कॉल करें।"),
        ("travel_time",
         "बस {time} चलेगी और सफ़र में {quantity:2:14:d} "
         "घंटे लगेंगे। मदद के लिए {phone} पर कॉल करें।"),
        ("emi_due",
         "आपका {amount:big} का लोन मंज़ूर हो "
         "गया है। आपकी अगली किस्त {date} को कटेगी।"),
        ("delivery_eta",
         "आपके पार्सल का वज़न {quantity:1:20:d} किलो है। "
         "डिलीवरी में कोई दिक्कत हो तो {phone} पर कॉल करें।"),
        ("delivery_eta",
         "आपके गैस सिलेंडर की अगली डिलीवरी {date} को होगी। "
         "डिलीवरी में कोई दिक्कत हो तो {phone} पर कॉल करें।"),
        ("travel_time", "आपकी कैब {code:vehicle} सोसाइटी के मुख्य गेट पर खड़ी है।"),
        ("order_confirmation",
         "गोदाम में {quantity:scale} बोरियाँ "
         "रखी हैं। मदद के लिए {phone} पर कॉल करें।"),
    ],
    "mr-IN": [
        ("bill_payment",
         "आपले पाण्याचे बिल {amount} आहे, कृपया वेळेत "
         "भरा. अधिक माहितीसाठी {phone} वर फोन करा."),
        ("delivery_eta",
         "आपल्या पार्सलचा ट्रॅकिंग क्रमांक {code:ref} आहे, "
         "तो जपून ठेवा. अधिक माहितीसाठी {phone} वर फोन करा."),
        ("travel_time",
         "बस {time} सुटेल आणि प्रवासाला {quantity:2:14:d} "
         "तास लागतील. अधिक माहितीसाठी {phone} वर फोन करा."),
        ("emi_due", "तुमचे वीज बिल {amount} आहे. तुमचा पुढचा हप्ता {date} रोजी कापला जाईल."),
        ("delivery_eta",
         "तुमच्या पार्सलचे वजन {quantity:1:20:d} "
         "किलो आहे. मदतीसाठी {phone} वर फोन करा."),
        ("appointment",
         "आपली पुढची तपासणी {date} रोजी आहे. "
         "अधिक माहितीसाठी {phone} वर फोन करा."),
        ("travel_time", "आपली गाडी {code:vehicle} इमारतीखाली उभी आहे."),
        ("order_confirmation",
         "टाकीत {quantity:1:900:d} लिटर पाणी "
         "शिल्लक आहे. मदतीसाठी {phone} वर फोन करा."),
    ],
    "gu-IN": [
        ("bill_payment", "તમારું વીજળીનું બિલ {amount} છે. મદદ માટે {phone} પર ફોન કરો."),
        ("kyc_reference",
         "તમારી ફરિયાદ નોંધાઈ ગઈ છે. ફરિયાદ નંબર {code:ref} "
         "છે, સાચવીને રાખજો. મદદ માટે {phone} પર ફોન કરો."),
        ("travel_time",
         "બસ {time} ઊપડશે અને મુસાફરીમાં {quantity:2:14:d} "
         "કલાક લાગશે. મદદ માટે {phone} પર ફોન કરો."),
        ("emi_due",
         "તમારા ખાતામાં {amount:big} જમા થયા "
         "છે. તમારો આગલો હપ્તો {date}ના રોજ કપાશે."),
        ("delivery_eta",
         "તમારા પાર્સલનું વજન {quantity:1:20:d} કિલો "
         "છે. કુરિયરની પૂછપરછ માટે {phone} પર ફોન કરજો."),
        ("appointment", "તમારી આગલી મુલાકાત {date}ના રોજ છે. મદદ માટે {phone} પર ફોન કરો."),
        ("travel_time", "તમારી ટેક્સી {code:vehicle} બહાર ઊભી છે."),
        ("order_confirmation",
         "ગોડાઉનમાં {quantity:scale} થેલીઓ "
         "પડી છે. મદદ માટે {phone} પર ફોન કરો."),
    ],
    "en-IN": [
        ("bill_payment", "Your electricity bill is {amount}. For help, please call {phone}."),
        ("kyc_reference",
         "Your complaint number is {code:ref}. Please "
         "keep it safe. For help, please call {phone}."),
        ("travel_time",
         "The bus leaves at {time} and the journey takes "
         "{quantity:2:14:d} hours. For help, please call {phone}."),
        ("emi_due",
         "Your loan of {amount:big} has been "
         "approved. Your next payment is due on {date}."),
        ("delivery_eta",
         "Your parcel weighs {quantity:2:20:d} kilos. To "
         "change your delivery slot, please call {phone}."),
        ("appointment",
         "Your next dental check-up is on "
         "{date}. For help, please call {phone}."),
        ("travel_time", "Your cab {code:vehicle} is waiting at the main gate."),
        ("bill_payment",
         "We have received your payment of {amount}. "
         "Thank you. Your next payment is due on {date}."),
    ],
}
# Written for this set, for the ranges and the percent sign. Nobody fluent has read these.
NEW = {
    "hi-IN": [
        ("delivery_eta",
         "आपका पार्सल {quantity:range:5:50} मिनट "
         "में पहुँचेगा, संपर्क नंबर {phone} है।"),
        ("appointment", "हमारा अधिकारी {date} को {time:range} के बीच आएगा।"),
        ("bill_payment",
         "मरम्मत का ख़र्च {amount:range} के बीच "
         "आएगा। सवाल हो तो {phone} पर कॉल करें।"),
        ("order_confirmation", "होटल की बुकिंग {date:range} की है, बुकिंग नंबर {code:ref} है।"),
        ("bill_payment",
         "इस बिल पर आपको {quantity:3:40:d}% "
         "की छूट मिली है, कुल राशि {amount} है।"),
    ],
    "mr-IN": [
        ("delivery_eta",
         "आपले पार्सल {quantity:range:5:50} मिनिटांत "
         "पोहोचेल, संपर्क क्रमांक {phone} आहे."),
        ("appointment", "आमचे कर्मचारी {date} रोजी {time:range} येतील."),
        ("bill_payment", "दुरुस्तीचा खर्च {amount:range} येईल. शंका असल्यास {phone} वर बोला."),
        ("order_confirmation",
         "हॉटेलची नोंदणी {date:range} अशी "
         "आहे, नोंदणी क्रमांक {code:ref} आहे."),
        ("bill_payment",
         "या बिलावर आपल्याला {quantity:3:40:d}% "
         "सूट मिळाली आहे, एकूण रक्कम {amount} आहे."),
    ],
    "gu-IN": [
        ("delivery_eta",
         "તમારું પાર્સલ {quantity:range:5:50} "
         "મિનિટમાં પહોંચશે, સંપર્ક નંબર {phone} છે."),
        ("appointment", "અમારા કર્મચારી {date}ના રોજ {time:range} આવશે."),
        ("bill_payment", "સમારકામનો ખર્ચ {amount:range} થશે, પ્રશ્ન હોય તો {phone} પર પૂછો."),
        ("order_confirmation",
         "હોટેલનું બુકિંગ {date:range} માટે "
         "છે, બુકિંગ નંબર {code:ref} છે."),
        ("bill_payment", "આ બિલ પર તમને {quantity:3:40:d}% છૂટ મળી છે, કુલ રકમ {amount} છે."),
    ],
    "en-IN": [
        ("delivery_eta",
         "Your parcel will arrive in {quantity:range:5:50} "
         "minutes. The contact number is {phone}."),
        ("appointment", "The technician will visit on {date}, {time:range}."),
        ("bill_payment", "The repair will cost {amount:range}. For questions, call {phone}."),
        ("order_confirmation",
         "Your hotel booking is for "
         "{date:range}, booking number {code:ref}."),
        ("bill_payment", "You got {quantity:3:40:d}% off this bill. The total is {amount}."),
    ],
}

# ---- word lists: those of voice_ai.bench.data, the names in data/bench, and these

MORE_FIRST = {
    "hi-IN": "अमित प्रिया राहुल नेहा विकास रेखा संजय गीता मनोज पल्लवी",
    "mr-IN": "राहुल स्नेहा मंदार वैशाली नितीन सुजाता प्रसाद अर्चना गणेश मृणाल",
    "gu-IN": "જયેશ હેતલ કેતન દિપ્તી રમેશ નીતા વિપુલ આરતી મહેશ સોનલ",
    "en-IN": "Priya Thomas Meera Vikram Sana George Kavita Rohit Maria Suresh",
}
MORE_LAST = {
    "hi-IN": "शर्मा गुप्ता मिश्रा चौधरी राठी त्रिपाठी पांडेय अग्रवाल सोलंकी मल्होत्रा",
    "mr-IN": "कुलकर्णी देशमुख जाधव पाटील भोसले साठे कदम शिंदे मोरे आपटे",
    "gu-IN": "પટેલ શાહ દેસાઈ જોષી ત્રિવેદી મહેતા પરમાર ચૌહાણ સોની રાવલ",
    "en-IN": "Fernandes Menon Iyer Khan Mathew Kapoor Reddy D'Souza Bose Nair",
}
FLOORS = {
    "hi-IN": "पहली मंज़िल|दूसरी मंज़िल|तीसरी मंज़िल|गेट 3|काउंटर 2",
    "mr-IN": "पहिला मजला|दुसरा मजला|तिसरा मजला|फलाट 3|खिडकी 2",
    "gu-IN": "પહેલો માળ|બીજો માળ|ત્રીજો માળ|પ્લેટફોર્મ 3|બારી 2",
    "en-IN": "First Floor|Second Floor|Third Floor|Platform 3|Counter 2",
}
MORE_STREET = {
    "hi-IN": "सूरज भवन|पुराना बस अड्डा|बिजली घर|शांति कुंज|गांधी मार्ग",
    "mr-IN": "सूर्यकिरण इमारत|जुने बस स्थानक|वीज भवन|शांती निवास|गांधी मार्ग",
    "gu-IN": "સૂર્યકિરણ ભવન|જૂનું બસ સ્ટેશન|વીજ ભવન|શાંતિ નિવાસ|ગાંધી માર્ગ",
    "en-IN": "Sunrise Building|Old Bus Stand|Power House|Peace Villa|Gandhi Road",
}
MORE_AREA = {
    "hi-IN": "स्टेशन रोड|मंडी मार्ग|तालाब रोड|राम नगर|शिवपुरी",
    "mr-IN": "मंडई रस्ता|तलाव रस्ता|बाजार पेठ|राम नगर|शिवाजी चौक",
    "gu-IN": "બજાર રોડ|સ્ટેશન માર્ગ|સરોવર માર્ગ|રામ નગર|શિવપુર",
    "en-IN": "Temple Street|Market Street|Lake Road|Ram Nagar|Station Road",
}

# ---- written formats, and how many of the PER_KIND values of a block each should have

QUOTA = {
    "amount": {"thousands": 6, "hundreds": 3, "paise": 5, "lakh_digits": 4, "scale": 3, "no_comma": 1,
               "rs": 1, "slash_dash": 1},
    "date": {"slash": 7, "dash": 3, "day_month": 5, "day_month_year": 5, "short_month": 2},
    "date en": {"slash": 7, "dash": 2, "day_month": 3, "day_month_year": 4, "short_month": 2, "ordinal": 2,
                "month_first": 3},
    "time": {"day_part": 12, "whole_hour": 4, "clock_24": 4, "am_pm": 4},
    "phone": {"5_5": 9, "solid": 5, "3_3_4": 3, "4_3_3": 2, "plus_91": 3},
    "code otp": {"digits_6": 3, "digits_3_3": 1, "mixed_6": 1},
    "code mixed": {"mixed_6": 1},
    "code pin": {"digits_4": 1},
    "code pincode": {"digits_6": 1, "digits_3_3": 1},
    "code vehicle": {"plate_spaces": 2, "plate_solid": 1, "plate_hyphens": 1},
    "code ref": {"hyphens_2": 2, "hyphens_4": 2, "prefix_digits": 2, "prefix_hyphen": 1, "mixed_9": 1},
    "address": {"house": 3, "floor": 1, "block": 1},
}
SCALES = {"lakh": 10**5, "crore": 10**7}
THOUSAND = {"hi-IN": "हज़ार", "mr-IN": "हजार", "gu-IN": "હજાર", "en-IN": "thousand"}


@dataclass(frozen=True)
class Shape:
    """One carrier sentence. `source` is templates, bench, heard or new."""

    id: str
    scenario: str
    text: str
    source: str

    def slots(self) -> list[tuple[str, str]]:
        return [s.partition(":")[::2] for s in re.findall(r"\{([^{}]+)\}", self.text)]

    def counts(self) -> Counter:
        """Values by kind; a range is two."""
        out = Counter()
        for kind, arg in self.slots():
            out[kind] += 2 if arg.startswith("range") else 1
        return out


def _bench_slot(kind: str, surface: str, value: str, scenario: str) -> str:
    """The slot a value of data/bench leaves behind: the same kind and size, any value."""
    if kind == "amount":
        return "{amount:big}" if re.search(r"[^\d₹,.\s]", surface) else "{amount}"
    if kind == "quantity":
        n = float(value)
        low = max(2, round(n / 2))
        return f"{{quantity:{low}:{max(low + 6, round(n * 1.8))}{':d' if '.' in value else ''}}}"
    if kind == "code":
        if " " in surface:
            arg = "vehicle"
        elif not value.isdigit() and scenario != "otp":
            arg = "ref"
        elif scenario == "address_confirmation":
            arg = "pincode"
        else:
            arg = "pin" if len(value) == 4 else "otp"
        return f"{{code:{arg}}}"
    return f"{{{kind}}}"


def _bench_shapes(language: str) -> list[Shape]:
    out = []
    for item in bench.load_items(language):
        text, at = "", 0
        whole = True
        for s in item.spans:
            surface = item.text[s.char_start : s.char_end]
            whole &= s.kind != "date" or not s.value.endswith("-00")  # a month alone fits no other sentence
            title = re.match(r"डॉक्टर ", surface) if s.kind == "name" else None
            text += item.text[at : s.char_start] + (title[0] if title else "")
            text += _bench_slot(s.kind.value, surface, s.value, item.scenario)
            at = s.char_end
        if whole:
            out.append(Shape(item.id, item.scenario, text + item.text[at:], "bench"))
    return out


def shapes(language: str) -> list[Shape]:
    """Every carrier sentence of a language, none twice."""
    lang = language[:2]
    out = [Shape(f"{lang}-n{i}", s, t, "new") for i, (s, t) in enumerate(NEW[language], 1)]
    out += [Shape(f"{lang}-h{i}", s, t, "heard") for i, (s, t) in enumerate(HEARD[language], 1)]
    out += _bench_shapes(language)
    # The bare hour count of a journey may be a decimal.
    hours = re.compile(r"\{quantity:2:14\}")
    out += [Shape(f"{lang}-t-{scenario}-{i}", scenario, hours.sub("{quantity:2:14:d}", t), "templates")
            for scenario, texts in TEMPLATES[language].items() for i, t in enumerate(texts, 1)]
    seen: set[str] = set()
    unique = []
    for s in out:
        words = re.sub(r"\{[^{}]+\}|[\s.,।;?]", "", s.text)
        if words not in seen and s.id not in LEFT_OUT:
            seen.add(words)
            mixed = s.id in NO_CODE_WORD
            unique.append(replace(s, text=s.text.replace("{code:otp}", "{code:mixed}")) if mixed else s)
    return unique


# `find_entities` takes digits alone for a code only when a word before them says so. These sentences have no
# such word: the ones with four digits are left out, the ones with six get letters and digits (K7B4M9). In
# mr-b12 the floor of the address is read into the code before it.
LEFT_OUT = frozenset(
    "hi-b10 mr-b06 mr-b12 mr-t-otp-1 mr-t-bank_balance-3 gu-b06 gu-b09 gu-t-otp-1 en-t-bank_balance-3 "
    "hi-t-bank_balance-1 gu-t-bank_balance-2".split()
)
NO_CODE_WORD = frozenset(
    "mr-b07 mr-b08 mr-t-otp-2 mr-t-otp-3 gu-b07 gu-t-otp-2 en-b07 en-b08 en-t-otp-2 en-t-otp-3".split()
)


def choose(pool: list[Shape], rng: random.Random, used: Counter) -> list[Shape]:
    """LINES shapes holding exactly PER_KIND values of every kind, each shape used about as often as the next.

    Every block has the ranges, the decimals and the percent signs: their sentences come first. The rest is a
    plain annealing: swap one shape for another, keep it if the counts or the evenness get better, and now
    and then if they do not.
    """
    counts = [[c[k] for k in KINDS] for c in (s.counts() for s in pool)]
    always = [i for i, s in enumerate(pool) if s.source == "new" or ":d}" in s.text or ":scale" in s.text]
    for _ in range(TRIES):
        picked = _anneal(counts, [used[s.id] for s in pool], always, rng)
        if picked:
            rng.shuffle(picked)
            used.update(pool[i].id for i in picked)
            return [pool[i] for i in picked]
    raise RuntimeError("no choice of sentences gives the counts; change LINES")


def _anneal(
    counts: list[list[int]], times: list[int], always: list[int], rng: random.Random
) -> list[int] | None:
    n = len(counts)
    picked = always + [i % n for i in rng.sample(range(2 * n), LINES - len(always))]
    for i in picked:
        times[i] += 1
    total = [sum(counts[i][k] for i in picked) for k in range(len(KINDS))]
    for step in range(60_000):
        off = sum(abs(t - PER_KIND) for t in total)
        if off == 0 and step > 20_000:
            return picked
        at, new = rng.randrange(len(always), LINES), rng.randrange(n)
        old = picked[at]
        if new == old or picked.count(new) == MOST:
            continue
        after = [t - x + y for t, x, y in zip(total, counts[old], counts[new], strict=True)]
        uneven = max(-1, min(1, times[new] + 1 - times[old]))
        worse = sum(abs(t - PER_KIND) for t in after) - off + 0.3 * uneven
        if worse <= 0 or rng.random() < 0.2 * 0.05 ** (worse * (1 + step / 10_000)):
            picked[at], total = new, after
            times[old] -= 1
            times[new] += 1
    return None


class Values:
    """Draws the values of one language, keeping each format near its quota."""

    def __init__(self, language: str, rng: random.Random):
        self.language, self.rng = language, rng
        self.words = bench._WORDS[language]
        self.done: dict[str, Counter] = defaultdict(Counter)
        names = [s.value.split() for i in bench.load_items(language) for s in i.spans if s.kind == "name"]
        names = [n for n in names if len(n) == 2]
        self.first = list(dict.fromkeys([*self.words["first"].split(), *(n[0] for n in names),
                                         *MORE_FIRST[language].split()]))
        self.last = list(dict.fromkeys([*self.words["last"].split(), *(n[1] for n in names),
                                        *MORE_LAST[language].split()]))
        self.street = [*self.words["street"], *MORE_STREET[language].split("|")]
        self.area = [*self.words["area"], *MORE_AREA[language].split("|")]

    def pick(self, key: str, allowed=lambda f: True) -> str:
        """The allowed format furthest behind its quota."""
        quota = {f: n for f, n in QUOTA[key].items() if allowed(f)}
        fmt = min(quota, key=lambda f: ((self.done[key][f] + 1) / quota[f], self.rng.random()))
        self.done[key][fmt] += 1
        return fmt

    def slot(self, kind: str, arg: str, shape: Shape) -> list[tuple[str, str, str]]:
        """[(text, value, format)]. For a range, two of them, with the dash at the end of the first text."""
        if arg.startswith("range"):
            return getattr(self, f"_{kind}_range")(arg)
        return [getattr(self, f"_{kind}")(arg, shape)]

    # -- amounts

    def _scaled(self, unit: str, low: int = 105, high: int = 995) -> tuple[str, int]:
        hundredths = self.rng.randrange(low, high, 5)
        number = f"{hundredths / 100:.2f}".rstrip("0").rstrip(".")
        return number, hundredths * SCALES[unit] // 100

    def _amount(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        rng = self.rng
        if arg == "big":
            fmt = rng.choice(("scale", "scale", "crore_digits"))
            self.done["amount"][fmt] += 1
            unit = rng.choice(("lakh", "crore"))
            number, value = self._scaled(unit)
            if fmt == "scale":
                return f"₹{number} {self.words[unit]}", str(value), f"scale_{unit}"
            value = rng.randrange(1_00_00_000, 9_99_00_000, 25_000)
            return f"₹{group_indian(value)}", str(value), fmt
        fmt = self.pick("amount", lambda f: f != "scale")
        if fmt == "hundreds":
            rupees = rng.randrange(101, 1000)
        elif fmt == "lakh_digits":
            rupees = rng.randrange(1_00_100, 9_99_000, rng.choice((1, 50, 500)))
        else:
            rupees = rng.randrange(1000, rng.choice((10_000, 100_000)))
        if fmt == "paise":
            paise = f"{rng.randrange(1, 100):02d}"
            return f"₹{group_indian(rupees)}.{paise}", f"{rupees}.{paise}", fmt
        text = {"no_comma": f"₹{rupees}", "rs": f"Rs. {group_indian(rupees)}",
                "slash_dash": f"₹{group_indian(rupees)}/-"}.get(fmt, f"₹{group_indian(rupees)}")
        return text, str(rupees), fmt

    def _amount_range(self, arg: str) -> list[tuple[str, str, str]]:
        if self.rng.random() < 0.5:
            low = self.rng.randrange(1, 8)
            high = low + self.rng.randrange(1, 3)
            return [(f"₹{low}-", str(low * 10**5), "range_low"),
                    (f"{high} {self.words['lakh']}", str(high * 10**5), "range_high")]
        low = self.rng.randrange(1000, 8000, 500)
        high = low + self.rng.randrange(500, 2500, 500)
        return [(f"₹{group_indian(low)}-", str(low), "range_low"),
                (group_indian(high), str(high), "range_high")]

    # -- dates

    def _day(self) -> dt.date:
        """Half of the dates can be misread with day and month swapped."""
        if self.rng.random() < 0.5:
            return dt.date(2027, self.rng.randrange(1, 13), self.rng.randrange(1, 13))
        return dt.date(2027, 1, 1) + dt.timedelta(days=self.rng.randrange(365))

    def _date(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        fmt = self.pick("date en" if self.language == "en-IN" else "date")
        day = self._day()
        month, d = self.words["months"].split()[day.month - 1], day.day
        nth = {1: "st", 2: "nd", 3: "rd"}.get(d % 10 if d // 10 != 1 else 0, "th")
        text = {
            "slash": f"{day:%d/%m/%Y}", "dash": f"{day:%d-%m-%Y}", "day_month": f"{d} {month}",
            "day_month_year": f"{d} {month} {day.year}",
            "short_month": f"{d} {MONTHS_EN[day.month - 1]} {day.year}",
            "ordinal": f"{d}{nth} {month}", "month_first": f"{month} {d}, {day.year}",
        }[fmt]
        yearless = fmt in ("day_month", "ordinal")
        return text, f"0000-{day:%m-%d}" if yearless else day.isoformat(), fmt

    def _date_range(self, arg: str) -> list[tuple[str, str, str]]:
        month, low = self.rng.randrange(1, 13), self.rng.randrange(1, 25)
        high = low + self.rng.randrange(2, 5)
        name = self.words["months"].split()[month - 1]
        return [(f"{low}-", f"0000-{month:02d}-{low:02d}", "range_low"),
                (f"{high} {name}", f"0000-{month:02d}-{high:02d}", "range_high")]

    # -- times

    def _part(self, hour: int) -> str:
        parts = bench._DAYPARTS[self.language][0]
        return parts[0 if hour < 4 else 1 if hour < 12 else 2 if hour < 16 else 3 if hour < 20 else 4]

    def _time(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        rng, english = self.rng, self.language == "en-IN"
        fmt = self.pick("time")
        hour = rng.randrange(13, 23) if fmt == "clock_24" else rng.randrange(7, 23)
        minute = 0 if fmt == "whole_hour" else rng.choice((5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55))
        twelve, half = (hour - 1) % 12 + 1, "AM" if hour < 12 else "PM"
        suffix = "" if english else " " + bench._DAYPARTS[self.language][1]
        value = f"{hour:02d}:{minute:02d}"
        if fmt == "clock_24":
            text = f"{hour}:{minute:02d}{suffix}"
        elif fmt == "whole_hour":
            text = f"{twelve} {half}" if english else f"{self._part(hour)} {twelve}{suffix}"
        elif fmt == "am_pm" and english:
            text = f"{twelve}.{minute:02d} {half.lower()}"
        elif fmt == "am_pm":  # Hindi goes on without a clock word; Marathi and Gujarati keep theirs
            text = f"{twelve}:{minute:02d} {half}" + ("" if self.language == "hi-IN" else suffix)
        elif english:
            text = f"{twelve}:{minute:02d} {half}"
        else:
            text = f"{self._part(hour)} {twelve}:{minute:02d}{suffix}"
        return text, value, "am_pm_dot" if english and fmt == "am_pm" else fmt

    def _time_range(self, arg: str) -> list[tuple[str, str, str]]:
        low = self.rng.choice((8, 9, 16, 17))
        high = low + 2
        a, b = (low - 1) % 12 + 1, (high - 1) % 12 + 1
        first, last = (f"{a}-", f"{b} {'AM' if low < 12 else 'PM'}") if self.language == "en-IN" else (
            f"{self._part(low)} {a}-", f"{b} {bench._DAYPARTS[self.language][1]}")
        return [(first, f"{low:02d}:00", "range_low"), (last, f"{high:02d}:00", "range_high")]

    # -- phones and codes

    def _phone(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        fmt = self.pick("phone")
        n = self.rng.choice("6789") + bench._digits(self.rng, 9)
        text = {"solid": n, "3_3_4": f"{n[:3]} {n[3:6]} {n[6:]}", "4_3_3": f"{n[:4]} {n[4:7]} {n[7:]}",
                "plus_91": f"+91 {n[:5]} {n[5:]}"}.get(fmt, f"{n[:5]} {n[5:]}")
        return text, n, fmt

    def _code(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        rng, fmt = self.rng, self.pick(f"code {arg}")
        digits, letters = (lambda n: bench._digits(rng, n)), (lambda n: bench._letters(rng, n))
        if fmt.startswith("digits"):
            code = digits(4) if arg == "pin" else str(rng.randrange(1, 9)) + digits(5)
            return (f"{code[:3]} {code[3:]}" if fmt == "digits_3_3" else code), code, fmt
        if fmt.startswith("plate"):
            parts = [rng.choice(("MH", "GJ", "KA", "UP", "DL")), digits(2), letters(2), digits(4)]
            joint = {"plate_spaces": " ", "plate_solid": "", "plate_hyphens": "-"}[fmt]
        elif fmt == "mixed_6":
            parts, joint = [letters(1), digits(1), letters(1), digits(1), letters(1), digits(1)], ""
        elif fmt == "mixed_9":
            parts, joint = [letters(2), digits(2), letters(1), digits(4)], ""
        elif fmt == "hyphens_2":
            parts, joint = [letters(2), digits(2) + letters(1), digits(4)], "-"
        elif fmt == "hyphens_4":
            parts, joint = [letters(2), digits(1) + letters(1) + digits(1) + letters(1), digits(4)], "-"
        else:
            parts = [rng.choice(("REF", "TKT", "CRN", "FRN", "GRV")), digits(5)]
            joint = "-" if fmt == "prefix_hyphen" else ""
        return joint.join(parts), "".join(parts), fmt

    # -- quantities

    def _quantity(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        rng = self.rng
        if arg == "scale":
            unit = rng.choice(("lakh", "thousand"))
            tenths = rng.randrange(11, 95)
            size = SCALES.get(unit, 1000)
            word = self.words["lakh"] if unit == "lakh" else THOUSAND[self.language]
            number = f"{tenths / 10:g}"
            return f"{number} {word}", str(tenths * size // 10), "scale"
        low, high, *decimal = arg.split(":")
        whole = rng.randint(int(low), int(high))
        if decimal and rng.random() < 0.8:
            half = rng.random() < 0.6
            part = rng.choice((".5", ".5", ".25", ".75") if half else [f".{i}" for i in "12346789"])
            return f"{whole}{part}", f"{whole}{part}", "half_quarter" if half else "decimal"
        return group_indian(whole), str(whole), "whole_comma" if whole > 999 else "whole"

    def _quantity_range(self, arg: str) -> list[tuple[str, str, str]]:
        low = self.rng.randrange(5, 50, 5)
        high = low + 5
        return [(f"{low}-", str(low), "range_low"), (str(high), str(high), "range_high")]

    # -- names and addresses

    def _name(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        text = f"{self.rng.choice(self.first)} {self.rng.choice(self.last)}"
        return text, text, "two_words"

    def _address(self, arg: str, shape: Shape) -> tuple[str, str, str]:
        rng, fmt = self.rng, self.pick("address")
        houses = self.words["house"].split()
        if fmt == "floor":
            start = rng.choice(FLOORS[self.language].split("|"))
        elif fmt == "block":
            start = f"{rng.choice(houses)} {rng.choice('ABCD')}-{rng.randrange(101, 999)}"
        else:
            start = f"{rng.choice(houses)} {rng.randrange(2, 999)}"
        text = f"{start}, {rng.choice(self.street)}, {rng.choice(self.area)}"
        return text, text, fmt


def fill(shape: Shape, values: Values, language: str) -> tuple[str, list[dict], list[str]]:
    """The line, its spans and the format tags."""
    text, spans, tags = "", [], []
    for i, piece in enumerate(re.split(r"\{([^{}]+)\}", shape.text)):
        if i % 2 == 0:  # Marathi and Gujarati join a case ending to a word, not to a figure
            joined = language in ("mr-IN", "gu-IN") and spans and text and not text[-1].isdigit()
            text += piece[1:] if joined and bench._POSTPOSITION.match(piece) else piece
            continue
        kind, _, arg = piece.partition(":")
        for surface, value, fmt in values.slot(kind, arg, shape):
            end = len(text) + len(surface.removesuffix("-"))
            tags.append(f"{len(spans)}:{kind}:{fmt}")
            spans.append({"kind": kind, "char_start": len(text), "char_end": end, "value": value})
            if fmt in ("slash", "dash") and int(value[8:]) <= 12 and value[5:7] != value[8:]:
                tags.append("date_swap")
            text += surface
    return text, spans, tags


def build(language: str, blocks: int, seed: int = SEED) -> list[BenchItem]:
    """`blocks` blocks of a language. The first blocks are the same however many are asked for."""
    pool, used, seen, out = shapes(language), Counter(), set(), []
    for block in range(1, blocks + 1):
        rng = random.Random(f"{language}:{seed}:{block}")
        values = Values(language, rng)
        for shape in choose(pool, rng, used):
            while True:
                text, spans, tags = fill(shape, values, language)
                if text not in seen:
                    break
            seen.add(text)
            at = len(out)
            out.append(BenchItem(
                id=f"ev-{language[:2]}-{at + 1:04d}", language=language, text=text, spans=spans,
                scenario=shape.scenario, needs_native_review=True,
                tags=[f"block:{block}", f"shape:{shape.id}", *dict.fromkeys(tags), f"voice:{at % VOICES + 1}",
                      f"pace:{PACES[at // VOICES % len(PACES)]}"],
            ))
    return out


def dump(items: list[BenchItem]) -> str:
    return "".join(json.dumps(i.model_dump(mode="json"), ensure_ascii=False) + "\n" for i in items)


def card(sets: dict[str, list[BenchItem]], size: str, seed: int) -> str:
    """README.md: what is in the set, counted from the lines themselves."""
    langs = list(sets)
    lines = sum(map(len, sets.values()))
    values = sum(len(i.spans) for items in sets.values() for i in items)
    head = "| | " + " | ".join(langs) + " |\n| --- |" + " --- |" * len(langs) + "\n"
    kinds = {x: Counter(s.kind.value for i in items for s in i.spans) for x, items in sets.items()}
    formats: dict[str, dict[tuple[str, str], int]] = {}
    for x, items in sets.items():
        formats[x] = Counter(tuple(t.split(":")[1:]) for i in items for t in i.tags if re.match(r"\d:", t))
    keys = sorted({k for f in formats.values() for k in f}, key=lambda k: (KINDS.index(k[0]), k[1]))
    pools = {x: {s.id: s for s in shapes(x)} for x in langs}
    sources = {x: Counter(pools[x][t[6:]].source for i in items for t in i.tags if t.startswith("shape:"))
               for x, items in sets.items()}
    distinct = {x: Counter(s.source for s in pools[x].values()
                           if any(f"shape:{s.id}" in i.tags for i in items)) for x, items in sets.items()}

    def row(name: str, cell) -> str:
        return f"| {name} | " + " | ".join(str(cell(x)) for x in langs) + " |\n"

    out = f"""# Evaluation set, {size} size

Written by `scripts/build_evalset.py` (seed {seed}); do not edit by hand. {lines} lines, {values} values.
The plan it is for: `docs/eval-plan.md`. Freeze it before a run and change nothing after.

**Everything here is invented.** A phone number here could belong to someone: never dial or message one.

- Schema: `BenchItem` in `src/voice_ai/bench/data.py`, the same as `data/bench/`.
- Each block of {LINES} lines a language holds exactly {PER_KIND} values of each kind.
- The first {LINES} lines of a file are the small size, so `--n {LINES}` picks it.
- Tags on a line: its block, its carrier sentence, the written format of each value, a voice slot and a speed.

## Values by kind

{head}"""
    for k in KINDS:
        out += row(k, lambda x, k=k: kinds[x][k])
    out += row("all values", lambda x: sum(kinds[x].values())) + row("lines", lambda x: len(sets[x]))
    out += row("dates that can be swapped", lambda x: sum("date_swap" in i.tags for i in sets[x]))
    out += "\n## Values by written format\n\n" + head.replace("| |", "| Kind, format |", 1)
    for k in keys:
        out += row(" ".join(k), lambda x, k=k: formats[x][k])
    out += "\n## Carrier sentences: different sentences (lines made from them)\n\n" + head
    names = {"templates": "`bench/templates.py`, read by nobody fluent", "bench": "lines of `data/bench`",
             "heard": "sentences heard on the listening pages", "new": "new, read by nobody fluent"}
    for source, name in names.items():
        out += row(name, lambda x, s=source: f"{distinct[x][s]} ({sources[x][s]})")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--size", choices=SIZES, default="middle")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sets = {x: build(x, SIZES[args.size], args.seed) for x in LANGUAGES}
    for language, items in sets.items():
        (args.out / f"{language[:2]}.jsonl").write_text(dump(items), encoding="utf-8")
    (args.out / "README.md").write_text(card(sets, args.size, args.seed), encoding="utf-8")
    print(f"{args.out}: {sum(map(len, sets.values()))} lines, "
          f"{sum(len(i.spans) for items in sets.values() for i in items)} values")


if __name__ == "__main__":
    main()
