import csv
import json
import random
import re
from collections import Counter
from functools import partial
from pathlib import Path

import pytest

from natspeak.adapt.capabilities import load_capabilities
from natspeak.adapt.models import ListenerContext
from natspeak.adapt.policy import make_plan
from natspeak.contracts.models import Utterance
from natspeak.text import spoken
from natspeak.text.entities import Entity, find_entities, match, name_similarity
from natspeak.text.normalize import normalize

# These cases are style v1, which the stored benchmark runs were made in.
# Style v3 is in test_natural_speech_match*.py.
normalize, make_plan = partial(normalize, style="v1"), partial(make_plan, style="v1")
LANGUAGES = ["hi-IN", "mr-IN", "gu-IN", "en-IN"]
KINDS = "amount date time phone code quantity name address".split()
FINDABLE = "amount date time phone code quantity".split()
N = 2000
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def value_of(kind: str, r: random.Random) -> str:
    """A seeded random canonical value. Names and places are made of nonsense syllables."""
    if kind == "amount":
        v = r.choice([r.randrange(100), r.randrange(10**4), r.randrange(10**9)])
        return f"{v}.{r.randrange(1, 100):02d}" if r.random() < 0.3 else str(v)
    if kind == "date":
        year, day = r.choice([0, r.randrange(1900, 2100)]), r.choice([0, *range(1, 29)])
        return f"{year:04d}-{r.randrange(1, 13):02d}-{day:02d}"
    if kind == "time":
        return f"{r.randrange(24):02d}:{r.choice([0, 15, 30, 45, r.randrange(60)]):02d}"
    if kind == "phone":
        return r.choice("6789") + "".join(r.choice("0123456789") for _ in range(9))
    if kind == "code":
        return "".join(
            r.choice("0123456789") if r.random() < 0.7 else r.choice(LETTERS)
            for _ in range(r.randrange(4, 11))
        )
    if kind == "quantity":
        if r.random() < 0.7:
            return str(r.randrange(10**5))
        return f"{r.randrange(100)}.{r.randrange(1, 10)}"

    def word() -> str:
        syllables = "ka ma ta ri su ne lo vi da pa".split()
        return "".join(r.choice(syllables) for _ in range(r.randrange(2, 4))).title()

    if kind == "name":
        return f"{word()} {word()}"
    return f"Flat {r.randrange(1, 999)}, {word()} Road, {word()} Nagar"


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("kind", KINDS)
def test_what_is_said_is_matched(kind, language):
    r = random.Random(f"{language}-{kind}")
    styles = [{}]
    if kind == "time":
        styles.append({"style": "colloquial"})
    if kind == "amount":
        styles.append({"style": "digits"})
    failures = []
    for _ in range(N):
        value = value_of(kind, r)
        for style in styles:
            said = spoken.say(kind, value, language, **style)
            if not match(kind, value, said, language).found:
                failures.append((value, said))
    assert not failures, (len(failures), failures[:5])

TEMPLATES = {
    "hi-IN": {
        "amount": "आपका बकाया {} है।",
        "date": "आखिरी तारीख {} है।",
        "time": "डिलीवरी {} होगी।",
        "phone": "हमें {} पर कॉल करें।",
        "code": "आपका OTP {} है।",
        "quantity": "आपको {} की छूट मिलेगी।",
    },
    "mr-IN": {
        "amount": "तुमची थकबाकी {} आहे.",
        "date": "शेवटची तारीख {} आहे.",
        "time": "डिलिव्हरी {} होईल.",
        "phone": "आम्हाला {} वर कॉल करा.",
        "code": "तुमचा OTP {} आहे.",
        "quantity": "तुम्हाला {} सूट मिळेल.",
    },
    "gu-IN": {
        "amount": "તમારી બાકી રકમ {} છે.",
        "date": "છેલ્લી તારીખ {} છે.",
        "time": "ડિલિવરી {} થશે.",
        "phone": "અમને {} પર કૉલ કરો.",
        "code": "તમારો OTP {} છે.",
        "quantity": "તમને {} છૂટ મળશે.",
    },
    "en-IN": {
        "amount": "Your balance is {}.",
        "date": "The last date is {}.",
        "time": "Delivery is at {}.",
        "phone": "Call us on {}.",
        "code": "Your OTP is {}.",
        "quantity": "You get a {} discount.",
    },
}
CLOCK_WORD = {"hi-IN": " बजे", "mr-IN": " वाजता", "gu-IN": " વાગ્યે", "en-IN": ""}
NATIVE_DIGITS = {
    "hi-IN": str.maketrans("0123456789", "०१२३४५६७८९"),
    "mr-IN": str.maketrans("0123456789", "०१२३४५६७८९"),
    "gu-IN": str.maketrans("0123456789", "૦૧૨૩૪૫૬૭૮૯"),
    "en-IN": {},
}
RUPEE_PREFIX = {"hi-IN": "रु. {}", "mr-IN": "रु. {}", "gu-IN": "રૂ. {}", "en-IN": "Rs {}"}


def indian(n: int) -> str:
    """12,34,567."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail, groups = s[:-3], s[-3:], []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + groups + [tail])


def displayed(kind: str, r: random.Random, language: str) -> tuple[str, str]:
    """(value as an application would write it, canonical value)."""
    if kind == "amount":
        v = r.choice([r.randrange(100), r.randrange(10**4), r.randrange(10**9)])
        shown, value = indian(v), str(v)
        if r.random() < 0.3:
            paise = r.randrange(1, 100)
            shown, value = f"{shown}.{paise:02d}", f"{v}.{paise:02d}"
        shown = r.choice(["₹{}", "₹ {}", "Rs. {}", RUPEE_PREFIX[language]]).format(shown)
    elif kind == "date":
        y, m, d = r.randrange(1900, 2100), r.randrange(1, 13), r.randrange(1, 29)
        shown, value = f"{d:02d}/{m:02d}/{y}", f"{y}-{m:02d}-{d:02d}"
    elif kind == "time":
        h, m = r.randrange(24), r.choice([0, 5, 15, 30, 45, r.randrange(60)])
        shown = value = f"{h:02d}:{m:02d}"
        if r.random() < 0.5:
            shown += CLOCK_WORD[language]
    elif kind == "phone":
        value = r.choice("6789") + "".join(r.choice("0123456789") for _ in range(9))
        shown = r.choice(
            [value, f"{value[:5]} {value[5:]}", f"+91 {value}", f"+91-{value[:5]}-{value[5:]}"]
        )
    elif kind == "code":
        if r.random() < 0.6:
            shown = "".join(r.choice("0123456789") for _ in range(r.randrange(4, 7)))
        else:  # like a vehicle number
            a, b = ("".join(r.choice("BCDFGHKLMNPR") for _ in range(2)) for _ in range(2))
            shown = f"{a}{r.randrange(10, 99)}{b}{r.randrange(1000, 9999)}"
        value = shown
    else:
        value = str(r.randrange(10**5)) if r.random() < 0.7 else f"{r.randrange(100)}.{r.randrange(1, 10)}"
        shown = value + r.choice(["%", ""])
    if kind != "code" and r.random() < 0.3:
        shown = shown.translate(NATIVE_DIGITS[language])
    return shown, value


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("kind", FINDABLE)
def test_entities_survive_normalize(kind, language):
    r = random.Random(f"{language}-{kind}-display")
    failures = []
    for _ in range(N):
        shown, value = displayed(kind, r, language)
        said = normalize(TEMPLATES[language][kind].format(shown), language).text
        got = [(e.kind, e.value) for e in find_entities(said, language)]
        if got != [(kind, value)]:
            failures.append((shown, said, got))
    assert not failures, (len(failures), failures[:5])


# ---- wrong values must not match


@pytest.mark.parametrize("language", LANGUAGES)
def test_no_two_numbers_below_hundred_are_confused(language):
    said = [spoken.say("amount", str(n), language) for n in range(100)]
    for n in range(100):
        for m in range(100):
            assert match("amount", str(n), said[m], language).found is (n == m), (n, said[m])


CONFUSABLE = [
    (29, 39), (39, 49), (49, 59), (59, 69), (25, 50), (15, 50), (13, 30), (16, 60), (19, 90),
    (67, 76), (79, 89), (45, 54), (100, 1000), (150, 250), (105, 150), (100000, 10000000),
]  # fmt: skip


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("a,b", CONFUSABLE)
def test_confusable_amounts_times_and_codes(a, b, language):
    for right, wrong in ((a, b), (b, a)):
        heard = spoken.say("amount", str(wrong), language)
        assert not match("amount", str(right), heard, language).found, heard
        assert not match("quantity", str(right), spoken.say("quantity", str(wrong), language), language).found
        if right < 60 and wrong < 60:
            heard = spoken.say("time", f"10:{wrong:02d}", language)
            assert not match("time", f"10:{right:02d}", heard, language).found, heard
        heard = spoken.say("code", f"{wrong:04d}", language)
        assert not match("code", f"{right:04d}", heard, language).found, heard


@pytest.mark.parametrize("language", LANGUAGES)
def test_one_wrong_digit_or_part_is_not_matched(language):
    r = random.Random(f"{language}-wrong")
    for _ in range(300):
        phone = value_of("phone", r)
        i = r.randrange(10)
        wrong = phone[:i] + str((int(phone[i]) + 1) % 10) + phone[i + 1 :]
        for heard in (wrong, phone[:-1], phone + "1", "1" + phone):
            assert not match("phone", phone, spoken.digits(heard, language), language).found, heard
        code = value_of("code", r)
        for heard in (code[:-1], code + "7", "7" + code, code[1:]):
            assert not match("code", code, spoken.digits(heard, language), language).found, (code, heard)
        heard = spoken.say("date", "2026-03-15", language)
        for value in ("2026-03-05", "2026-04-15", "2025-03-15"):
            assert not match("date", value, heard, language).found
        assert not match("time", "05:30", spoken.say("time", "17:30", language), language).found
        assert not match("amount", "50", spoken.say("amount", "0.50", language), language).found
        assert not match("amount", "29", spoken.say("amount", "29.50", language), language).found


# ---- what recognisers write


@pytest.mark.parametrize(
    "kind,value,heard",
    [
        ("amount", "12450", "मेरे ₹12,450 बकाया हैं"),
        ("amount", "12450", "૧૨,૪૫૦ રૂપિયા"),
        ("amount", "12450", "12 हज़ार 450 रुपये"),
        ("amount", "125000", "one point two five lakh"),
        ("amount", "150", "डेढ़ सौ रुपये"),
        ("amount", "250", "અઢીસો રૂપિયા"),
        ("amount", "350", "साडेतीनशे रुपये"),
        ("amount", "25", "आपको ट्वेंटी फाइव रुपये देने हैं"),
        ("amount", "25", "आपको twenty five rupees देने हैं"),
        ("phone", "9876543210", "नाइन एट सेवन सिक्स फाइव फोर थ्री टू वन ज़ीरो"),
        ("phone", "9977720000", "डबल नाइन ट्रिपल सेवन टू ट्रिपल ज़ीरो ज़ीरो"),
        ("phone", "9876543210", "ninety eight seventy six fifty four thirty two ten"),
        ("phone", "9876543210", "+91-98765-43210"),
        ("phone", "9876543210", "૯૮૭૬૫ ૪૩૨૧૦"),
        ("code", "MH12AB1234", "एम एच बारह ए बी एक दो तीन चार"),
        ("code", "MH12AB1234", "MH 12 AB 1234"),
        ("code", "4821", "your OTP is forty eight twenty one"),
        ("code", "7700", "double seven double oh"),
        ("time", "17:30", "शाम को साढ़े पाँच बजे"),
        ("time", "17:30", "half past five in the evening"),
        ("time", "17:30", "5:30 p.m."),
        ("time", "17:30", "१७:३०"),
        ("time", "09:45", "सकाळी पावणे दहा वाजता"),
        ("time", "13:30", "બપોરે દોઢ વાગ્યે"),
        ("date", "2026-03-05", "5th of March, 2026"),
        ("date", "2026-03-05", "पाँच मार्च ट्वेंटी ट्वेंटी सिक्स"),
        ("date", "2026-03-05", "5/3/26"),
        ("date", "0000-03-01", "पहली मार्च को"),
        ("name", "Sharma", "शर्मा"),
        ("name", "Sharma", "શર્મા"),
        ("name", "Priya Deshmukh", "मैं प्रिया देशमुख बोल रही हूँ"),
        ("address", "Flat 12, Gulmohar Road", "फ्लैट बारह गुलमोहर रोड"),
    ],
)
def test_recogniser_formats(kind, value, heard):
    got = match(kind, value, heard, "hi-IN")
    assert got.found and got.heard, got


# These pairs set NAME_THRESHOLD = 0.85: the same name across scripts scores above it, a different
# but similar-sounding name below. All names are generic surnames or given names, not people.
SAME = """Sharma:शर्मा Sharma:શર્મા Deshmukh:देशमुख Kulkarni:कुलकर्णी Patil:पाटील Joshi:जोशी Mehta:મહેતા
Shaikh:शेख Gupta:गुप्ता Krishna:कृष्ण Nair:नायर Chaudhary:चौधरी Singh:सिंह Desai:દેસાઈ Makwana:મકવાણા
Deshpande:देशपांडे Priya:प्रिया Sneha:स्नेहा Lakshmi:लक्ष्मी Rathod:રાઠોડ Gaikwad:गायकवाड Banerjee:बनर्जी
Chavan:चव्हाण Trivedi:ત્રિવેદી Parekh:પારેખ Pandey:पांडे Pandey:પાંડે Dubey:दुबे Chaubey:चौबे Rao:राव Rao:રાવ
Bhalerao:भालेराव Iyer:अय्यर Iyer:ઐયર Iyengar:अय्यंगार""".split()
DIFFERENT = """Patil:Patel Sharma:Verma Ramesh:Rajesh Sunita:Sumita Anita:Anil Aditi:Aditya Sunil:Sunita
Mehta:Mehra Joshi:Doshi Kiran:Karan Neha:Sneha Gupta:Gupte Pawar:Parmar Manish:Manisha Amit:Sumit
Rana:Raina Pandey:Pandya Pandey:Pandit Pandey:पंड्या Dubey:Dubai Rao:Ravi Rao:Roy Rao:राय Rao:रवि Rao:Raj
Iyer:Nair Iyer:Ajay Iyer:अमर Iyer:Ayesha""".split()


@pytest.mark.parametrize("pair", SAME)
def test_same_name_in_two_scripts(pair):
    a, b = pair.split(":")
    assert name_similarity(a, b) >= 0.85


@pytest.mark.parametrize("pair", DIFFERENT)
def test_similar_names_stay_apart(pair):
    a, b = pair.split(":")
    assert name_similarity(a, b) < 0.85
    assert not match("name", f"{a} Joshi", f"{b} Joshi", "en-IN").found


def test_address_needs_the_right_number():
    got = match("address", "Flat 12, Gulmohar Road", "फ्लैट तेरह गुलमोहर रोड", "hi-IN")
    assert not got.found and got.how == "wrong or missing number"


def test_partial_and_loose_matches_say_why():
    assert match("date", "2026-03-05", "पाँच मार्च", "hi-IN").how == "year missing"
    loose = match("time", "17:30", "पाँच बजकर तीस मिनट", "hi-IN")
    assert loose.found and loose.score < 1


def test_offsets_and_mixed_scripts():
    text = "Order के लिए ₹1,500 और ૨૫% बाकी है, 98765 43210 पर call करें।"
    found = find_entities(text, "hi-IN")
    assert [(e.kind, e.value, text[e.char_start : e.char_end]) for e in found] == [
        ("amount", "1500", "₹1,500"),
        ("quantity", "25", "૨૫%"),
        ("phone", "9876543210", "98765 43210"),
    ]
    assert all(isinstance(e, Entity) for e in found)


# ---- found by review: each of these was wrong once


@pytest.mark.parametrize(
    "value,wrong,heard",
    [
        ("5099", "5000", "पाँच हज़ार निन्यानबे रुपये"),
        ("1299", "1200", "बारह सौ निन्यानबे रुपये"),
        ("3097", "3000", "तीन हजार सत्याण्णव रुपये"),
        ("5044", "5000", "પાંચ હજાર ચુમ્માલીસ રૂપિયા"),
        ("12450", "12400", "ट्वेल्व थाउज़ेंड फोर हंड्रेड एंड फिफ्टी रुपीज़"),
        ("450", "50", "4 सौ 50 रुपये"),
        ("450", "50", "four fifty rupees"),
        ("12450", "50", "12 thousand 4 hundred 50 rupees"),
        ("12450", "50", "twelve thousand four fifty rupees"),
        ("12450", "450", "12 450 रुपये"),
    ],
)
def test_whole_amount_and_never_a_piece_of_it(value, wrong, heard):
    assert match("amount", value, heard, "hi-IN").found
    assert not match("amount", wrong, heard, "hi-IN").found


def test_unknown_word_before_the_currency_blocks_the_number():
    assert not match("amount", "5000", "पाँच हज़ार झमकू रुपये", "hi-IN").found
    assert match("amount", "5000", "पाँच हज़ार के रुपये", "hi-IN").found


@pytest.mark.parametrize(
    "word",
    "निन्यानबे:99 इक्यानबे:91 उन्तीस:29 चवालीस:44 उनासी:79 तेहेतीस:33 सत्याऐंशी:87 ચાળીસ:40 એંશી:80 "
    "નવાણું:99 ઓગણસિત્તેર:69 છવીસ:26".split(),
)
def test_other_spellings(word):
    said, value = word.split(":")
    assert match("amount", value, f"{said} रुपये", "hi-IN").found


@pytest.mark.parametrize(
    "kind,value,heard",
    [
        ("code", "4821", "आपका OTP 4821 पाँच मिनट में खत्म होगा"),
        ("code", "4821", "OTP 4821, 2 मिनट तक वैध"),
        ("code", "4821", "तुमचा OTP 4821 पाच मिनिटांसाठी वैध आहे"),
        ("code", "4821", "OTP 4821 5 minutes"),
        ("phone", "9876543210", "98765 43210, 9 बजे के बाद"),
        ("phone", "9123456780", "9123456780, 9876543210"),
        ("date", "0000-12-25", "25 डिसेंबरला"),
        ("date", "0000-12-25", "पंचवीस डिसेंबरपर्यंत"),
        ("date", "0000-12-25", "25 ડિસેમ્બરે"),
        ("date", "0000-12-25", "25 ડિસેમ્બરના રોજ"),
        ("amount", "5000", "पाच हजारांची"),
        ("amount", "5000", "પાંચ હજારની"),
        ("code", "MH12AB3456", "mh 12 ab 3456"),
        ("code", "MH12AB3456", "Mh 12 Ab 3456"),
        ("code", "MH12AB3456", "m h twelve a b three four five six"),
        ("code", "GJ01KA7788", "g j zero one k a seven seven eight eight"),
        ("code", "A4B7", "a 4 b 7"),
        ("address", "B-204, Sai Nagar", "बी टू ज़ीरो फोर साई नगर"),
    ],
)
def test_reviewed_forms_are_matched(kind, value, heard):
    assert match(kind, value, heard, "hi-IN").found


@pytest.mark.parametrize(
    "right,wrong,heard",
    [
        ("05:30", "17:30", "સવારના 5:30 વાગ્યે"),
        ("05:30", "17:30", "सकाळच्या 5:30 वाजता"),
        ("05:30", "17:30", "पहाटे साडेपाच वाजता"),
        ("05:30", "17:30", "तड़के साढ़े पाँच बजे"),
        ("17:30", "05:30", "સાંજના 5:30 વાગ્યે"),
        ("17:30", "05:30", "सायंकाळी साडेपाच वाजता"),
    ],
)
def test_part_of_day_with_case_ending(right, wrong, heard):
    assert match("time", right, heard, "mr-IN").found
    assert not match("time", wrong, heard, "mr-IN").found


@pytest.mark.parametrize("word", ["बारात", "સોનું", "સોના"])
def test_endings_do_not_make_numbers_of_other_words(word):
    assert find_entities(word, "hi-IN") == []


@pytest.mark.parametrize("value,heard", [("25", "25 दिसंबर तक भुगतान करें"), ("5", "शाम पाँच बजे")])
def test_a_date_or_hour_is_not_an_amount(value, heard):
    assert not match("amount", value, heard, "hi-IN").found


def test_ordinals_as_written_give_a_date_and_no_code():
    found = find_entities("the 1st and 2nd EMI", "en-IN")
    assert "code" not in [e.kind for e in found]
    assert [e.value for e in find_entities("Pay by 2nd March", "en-IN")] == ["0000-03-02"]


# ---- found by the second review: a match, or a miss, that was wrong


@pytest.mark.parametrize("value,wrong,heard", [
    (None, "5000", "पाँच हज़ार निन्यानवें"),  # a spelling of 99 that is not in the word lists
    (None, "5000", "पाँच हज़ार निन्यानवें का भुगतान"),
    (None, "5000", "five thousand ninty"),
    (None, "5000", "पाँच हज़ार झमकू सौ रुपये"),
    (None, "100", "पाँच हज़ार झमकू सौ रुपये"),
    ("5000", "5099", "पाँच हज़ार बकाया है"),  # ordinary words after a number are not part of it
    ("5000", "5012", "पाच हजार भरा"),
    ("500", "522", "पाँच सौ बस"),
    ("4000", "4018", "ચાર હજાર ઉધાર છે"),
    ("5000", "5030", "five thousand for this"),
])  # fmt: skip
def test_a_number_that_goes_on_in_an_unknown_word_does_not_count(value, wrong, heard):
    for kind in ("amount", "quantity"):
        assert not match(kind, wrong, heard, "hi-IN").found
        assert value is None or match(kind, value, heard, "hi-IN").found


@pytest.mark.parametrize("value,heard", [
    ("Flat 12", "Flat 12 13"), ("Flat 12", "Flat 12 B"), ("Flat 1", "Flat 1 1"), ("Flat 12", "फ्लैट बारह तेरह"),
    ("Flat 12, Gulmohar Road", "Flat 12, Tower 3, Gulmohar Road"),
    ("Flat 12, Gulmohar Road", "Flat 112, Gulmohar Road"),
    ("Flat 12B, Gulmohar Road", "Flat 12, Gulmohar Road"),
    ("Flat 12, 3rd Cross", "Flat 12, 4th Cross"),
])  # fmt: skip
def test_a_number_that_is_not_in_the_address_is_not_ignored(value, heard):
    assert not match("address", value, heard, "hi-IN").found


@pytest.mark.parametrize("value,heard", [
    ("Flat 12, Gulmohar Road", "Order 45 goes to Flat 12, Gulmohar Road at 5 pm"),
    ("Third Floor, Kamal Plaza", "Bring 3 copies to Third Floor, Kamal Plaza."),
    ("Flat 12, Sai Nagar", "फ्लैट बारह के पास साई नगर"),
    ("Flat 12, 3rd Cross", "flat twelve third cross"),
    ("B-204, Sai Nagar", "बी टू ज़ीरो फोर साई नगर पर 5 बजे"),
])  # fmt: skip
def test_numbers_elsewhere_in_the_sentence_do_not_spoil_an_address(value, heard):
    assert match("address", value, heard, "hi-IN").found


@pytest.mark.parametrize("right,wrong,heard", [
    ("17:30", "05:30", "शाम साढ़े पाँच"), ("17:30", "18:30", "डिलीवरी साढ़े पाँच तक होगी"),
    ("09:45", "10:15", "सकाळी पावणे दहा"), ("17:30", "05:30", "સાંજે સાડા પાંચ"), ("13:30", "02:30", "दोपहर डेढ़"),
    ("17:15", "17:45", "शाम सवा पाँच"),
])  # fmt: skip
def test_a_clock_time_without_a_clock_word(right, wrong, heard):
    assert match("time", right, heard, "hi-IN").found
    assert not match("time", wrong, heard, "hi-IN").found


@pytest.mark.parametrize("heard", [
    "साढ़े पाँच किलो", "साढ़े पाँच रुपये", "साढ़े पाँच हज़ार", "साढ़े पाँच घंटे", "साडेपाच टक्के", "5.5"
])  # fmt: skip
def test_other_halves_are_not_times(heard):
    assert not match("time", "05:30", heard, "hi-IN").found
    assert "time" not in [e.kind for e in find_entities(heard, "hi-IN")]


@pytest.mark.parametrize("right,wrong,heard", [
    ("0000-12-25", "0000-11-25", "25/12 तक भरें"),
    ("0000-12-05", "0000-05-12", "५/१२ तक"),
    ("2026-12-25", "2025-12-25", "25 12 2026"),
    ("2026-12-05", "2026-05-12", "5 12 2026"),
    ("2026-12-25", "2026-12-26", "पच्चीस बारह दो हज़ार छब्बीस"),
    ("2026-12-25", "2020-12-25", "twenty five twelve twenty twenty six"),
])  # fmt: skip
def test_a_date_without_a_month_name(right, wrong, heard):
    assert match("date", right, heard, "hi-IN").found
    assert not match("date", wrong, heard, "hi-IN").found


@pytest.mark.parametrize("value,heard", [
    ("0000-07-24", "24/7 सेवा"), ("2026-12-25", "9 25 12 2026"), ("2026-12-25", "25/12"),
    ("0000-12-25", "25 12"),
    ("0000-12-25", "12/25"), ("0000-12-25", "1/25/12"),
])  # fmt: skip
def test_other_pairs_of_numbers_are_not_dates(value, heard):
    assert not match("date", value, heard, "hi-IN").found


def test_a_short_date_is_not_an_amount():
    assert not match("amount", "25", "25/12 तक", "hi-IN").found


# ---- found by the third review: quantities read as times and dates


@pytest.mark.parametrize("value,phrases", [
    ("02:15", "सवा दो घंटों में|सव्वा दोन तासांनी|સવા બે કલાકમાં|सवा दो की दर"),
    ("14:30", "ढाई महीनों में|ढाई सालों से|અઢી વર્ષની|अडीच इंच पाइप|ढाई चम्मच चीनी|ढाई गज कपड़ा|ढाई से तीन महीने|"
              "ढाई, तीन घंटे|ढाई-तीन किलो|ढाई या तीन किलो|दो-ढाई"),
    ("02:30", "सुबह ढाई चम्मच चीनी"),  # a part of the day does not make it a time
    ("15:30", "साढ़े तीन बीघा ज़मीन है|साडेतीन युनिट वीज|સાડા ત્રણ વીઘા જમીન|साडेतीनची रक्कम|साडेतीन वर्षांनी|साडेतीन पट"),
])  # fmt: skip
def test_a_fraction_that_counts_something_is_not_a_time(value, phrases):
    for heard in phrases.split("|"):
        assert not match("time", value, heard, "hi-IN").found, heard
        assert "time" not in [e.kind for e in find_entities(heard, "hi-IN")], heard


@pytest.mark.parametrize("heard", [
    "साडेपाचला या", "साडेपाचपर्यंत", "साडेपाचच्या आधी", "साडेपाच नंतर", "સાડા પાંચ સુધી", "સાડા પાંચે", "સાડા પાંચ પછી",
    "साढ़े पाँच के बाद", "साढ़े पाँच से पहले", "साढ़े पाँच शाम को", "साढ़े पाँच, ठीक है", "साढ़े पाँच पर मिलेंगे",
])  # fmt: skip
def test_a_fraction_before_a_word_that_follows_a_moment_is_a_time(heard):
    assert match("time", "17:30", heard, "hi-IN").found
    assert not match("time", "17:45", heard, "hi-IN").found


@pytest.mark.parametrize("value,phrases", [
    ("0000-02-01", "take 1/2 tablet daily|1/2 किलो चीनी|1/2 किलो साखर|1/2 કિલો ખાંડ|paid 1/2 of it|1/2|by 1/2|"
                   "due 1/2 payment|1/2 तक भरें"),
    ("0000-04-03", "3/4 inch pipe|on 3/4 inch pipe|3/4 भरा है"),
    ("0000-10-09", "score 9/10|rated 9/10."),
    ("0000-12-25", "Flat 25/12, Kamal Road"),
    ("2000-03-02", "दो तीन दो हज़ार रुपये|दोन तीन दोन हजार रुपये|બે ત્રણ બે હજાર રૂપિયા|two, three 2000 rupee notes|"
                   "दो तीन दो हज़ार लोग|two three two thousand people"),
    ("2026-12-25", "₹25 12 2026|25 12 2026 rupees"),
])  # fmt: skip
def test_fractions_and_counts_are_not_dates(value, phrases):
    for heard in phrases.split("|"):
        assert not match("date", value, heard, "hi-IN").found, heard


@pytest.mark.parametrize("value,phrases", [
    ("0000-02-01", "1/2 को|due on 1/2.|तारीख 1/2 है|1/2 तारीख"),
    ("0000-03-05", "5/3 को|on 5/3|5/3 तक|by 5/3"),
    ("0000-12-25", "25/12|by 25/12|25/12 से पहले|25/12 ના રોજ|25/12ला|due 25/12 for Rs 500"),
    ("2026-03-05", "5 3 2026 को|पाँच तीन दो हज़ार छब्बीस|पाँच तीन दो हज़ार छब्बीस की किस्त"),
])  # fmt: skip
def test_numbers_marked_as_a_date_are_dates(value, phrases):
    for heard in phrases.split("|"):
        assert match("date", value, heard, "hi-IN").found, heard


@pytest.mark.parametrize("value,heard,found", [
    ("5000", "પાંચ હજાર અંદર", True), ("5000", "પાંચ હજાર નવું ખાતું", True), ("5000", "पाँच हज़ार उन्नति", True),
    ("5000", "पाँच हज़ार सत्र", True), ("5000", "पाँच हज़ार छैसौ", False), ("500", "five hundred fivty", False),
    ("12", "12 for Rs 500", False), ("500", "12 for Rs 500", True),
])  # fmt: skip
def test_words_that_resemble_numbers(value, heard, found):
    assert match("amount", value, heard, "hi-IN").found is found


@pytest.mark.parametrize("heard,found", [
    ("Flat 12 I think Kamal Road", True), ("Flat 12 I, Kamal Road", False),
    ("Flat 12, 2nd floor, Kamal Road", True), ("फ्लैट बारह दूसरी मंज़िल कमल रोड", True),
    ("Flat 12, Tower 3, Kamal Road", False), ("Flat 12 13, 2nd floor, Kamal Road", False),
])  # fmt: skip
def test_what_may_stand_inside_an_address(heard, found):
    assert match("address", "Flat 12, Kamal Road", heard, "en-IN").found is found
    assert not match("address", "Flat 12, 4th floor, Kamal Road", heard, "en-IN").found


@pytest.mark.parametrize(
    "heard,language",
    [
        ("બાર વાગ્યે પંચાવન મિનિટ", "gu-IN"),
        ("સમય બપોરે બાર વાગ્યે પંચાવન મિનિટે છે", "gu-IN"),
        ("बारह बजे पचपन मिनट", "hi-IN"),
        ("बारा वाजता पंचावन्न मिनिटे", "mr-IN"),
    ],
)
def test_minutes_said_after_the_clock_word(heard, language):
    assert match("time", "12:55", heard, language).found
    assert not match("time", "12:00", heard, language).found
    assert not match("time", "12:45", heard, language).found


@pytest.mark.parametrize(
    "heard", ["पाँच बजे दस मिनट पहले आइए", "પાંચ વાગ્યે, દસ મિનિટ લાગશે", "पाच वाजता दहा लोक"]
)
def test_minutes_that_count_something_else_are_not_the_time(heard):
    assert match("time", "05:00", heard, "hi-IN").found
    assert not match("time", "05:10", heard, "hi-IN").found


@pytest.mark.parametrize(
    "heard",
    [
        "eighteen hundred, one zero six, zero seven zero",
        "Call eighteen hundred one zero six zero seven zero.",
        "one eight zero zero, one hundred six, zero seventy",
        "अठारह सौ एक शून्य छ शून्य सात शून्य",
        "अठराशे एक शून्य सहा शून्य सात शून्य",
        "અઢારસો એક શૂન્ય છ શૂન્ય સાત શૂન્ય",
        "અઢારસો, એકસો છ, શૂન્ય સિત્તેર",
    ],
)
def test_a_number_read_in_groups(heard):
    for kind in ("phone", "code"):
        assert match(kind, "1800106070", heard, "en-IN").found, kind
        assert not match(kind, "1800106071", heard, "en-IN").found, kind
        assert not match(kind, "1800160070", heard, "en-IN").found, kind


@pytest.mark.parametrize("six", ["छ", "छह", "छः", "छे"])
def test_hindi_six_in_its_spellings(six):
    assert match("code", "46", f"कोड चार {six}", "hi-IN").found
    assert match("quantity", "6", f"{six} किस्तें बाकी हैं", "hi-IN").found


@pytest.mark.parametrize(
    "value,heard",
    [("0000-10-09", "નવ બાય દસ"), ("2027-10-09", "તારીખ શૂન્ય નવ બાય દસ બાય બે હજાર સત્તાવીસ છે")],
)
def test_nine_by_ten_is_not_a_date(value, heard):
    """A vendor's misreading of a slash date: a listener would hear no date in it, so it stays a miss."""
    assert not match("date", value, heard, "gu-IN").found


@pytest.mark.parametrize(
    "value, heard, language",
    [
        ("स्वाती सोनटक्के", "स्वाती सोनटक्केजी सोसायटीचे देखभाल शुल्क थकले आहे", "mr-IN"),  # seen on dev clips
        ("ભાવેશ અંતાણી", "ભાવેશ અંતાણીજી ગયા માલના", "gu-IN"),  # seen on dev clips
        ("प्रकाश वर्मा", "नमस्ते प्रकाश वर्माजी, आपके खाते में", "hi-IN"),
        ("Rohit Sharma", "Hello Rohit Sharmaji, your order", "en-IN"),
        ("प्रिया शर्मा", "Priya Sharmaji", "hi-IN"),
        ("Rohit Sharma", "Rohit Sharma ji", "en-IN"),
        ("Anil Banerji", "Anil Banerji", "en-IN"),
        ("शिवाजी", "शिवाजी आले", "mr-IN"),
        ("अनिल बनर्जी", "अनिल बनर्जीजी नमस्ते", "hi-IN"),
    ],
)
def test_an_honorific_written_onto_a_name_does_not_hide_it(value, heard, language):
    assert match("name", value, heard, language).found


@pytest.mark.parametrize(
    "value, heard, language",
    [
        ("Shiva", "Shivaji", "en-IN"),  # names that end in the letters are other people's names
        ("शिवा", "शिवाजी", "mr-IN"),
        ("Bala", "Balaji", "en-IN"),
        ("राम", "रामजी", "hi-IN"),
        ("કાન", "કાનજી", "gu-IN"),
        ("Anil Baner", "Anil Banerji", "en-IN"),
        ("प्रकाश वर्मा", "प्रकाश शर्माजी", "hi-IN"),  # the rest of the name must still match
        ("સ્વાતિ અંતાણી", "ભાવેશ અંતાણીજી", "gu-IN"),
        ("Shiva Kumar", "Shivaji Kumar", "en-IN"),  # only after the whole name
        ("Sharma Joshi", "Sharmaji Joshi", "en-IN"),
    ],
)
def test_taking_an_honorific_off_never_finds_another_name(value, heard, language):
    assert not match("name", value, heard, language).found


# ---- strict mode: what a listener could recover (the rule in data/probe/findings.md)

PROBE = Path(__file__).parents[2] / "data" / "probe"
READING_KINDS = {
    "amount": "amount", "paise": "amount", "time": "time", "clock": "time", "phone": "phone",
    "tollfree": "phone", "otp": "code", "pin": "code", "code": "code",
    "date": "date", "date2": "date", "date3": "date", "date4": "date", "date5": "date",
}  # fmt: skip
READING_TIMES = {
    "6:30 PM": "18:30", "11:45 AM": "11:45", "4:05 PM": "16:05", "સાંજે 7:45 વાગ્યે": "19:45",
    "शाम 5:55 बजे": "17:55", "रात्री 9:05 वाजता": "21:05",
}  # fmt: skip


def graded_readings():
    """(kind, canonical value, transcript, language, hand grade) of every one-value reading of the probe."""
    out = []
    for name, heard in (("readings.csv", "heard_by_saaras_verbatim"), ("readings_more.csv", "heard")):
        with open(PROBE / name, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                kind, value = READING_KINDS.get(r["kind"]), r["written"]
                if kind is None:  # whole call lines, with several values
                    continue
                if kind == "time":
                    value = READING_TIMES[value]
                elif kind == "date":
                    value = "-".join(reversed(value[:10].split("/")))
                else:
                    value = re.sub("[₹, -]", "", value)
                rewrite = (r.get("rewrite_heard"), r.get("rewrite_verdict"))
                for text, grade in ((r[heard], r["verdict"]), rewrite):
                    if grade in ("wrong", "odd", "correct"):
                        out.append((kind, value, text, r["language"], grade))
    return out


def test_strict_mode_agrees_with_the_hand_grades():
    readings = graded_readings()
    count = Counter((kind, grade == "wrong") for kind, *_, grade in readings)
    assert count == {
        ("amount", True): 2, ("amount", False): 52, ("date", True): 20, ("date", False): 40,
        ("time", True): 18, ("time", False): 38, ("phone", False): 36, ("code", True): 3, ("code", False): 72,
    }  # fmt: skip
    wrong = [r for r in readings if match(*r[:4], strict=True).found is (r[4] == "wrong")]
    assert not wrong, (len(wrong), wrong[:5])


def test_strict_mode_says_which_half_was_lost():
    wrong = [r for r in graded_readings() if r[4] == "wrong"]
    how = Counter(match(*r[:4], strict=True).how for r in wrong if r[0] == "time")
    assert how == {"half of day missing": 18}
    how = Counter(match(*r[:4], strict=True).how for r in wrong if r[0] == "date")
    assert how["month not named"] == 3 and how["day and month swapped"] == 11


@pytest.mark.parametrize("language", LANGUAGES)
def test_strict_mode_hears_every_time_we_say_and_never_the_other_half(language):
    for hour in range(24):
        for minute in (0, 5, 15, 30, 45, 52):
            for style in ("plain", "colloquial", "short"):
                said = spoken.clock(f"{hour:02d}:{minute:02d}", language, style=style)
                assert match("time", f"{hour:02d}:{minute:02d}", said, language, strict=True).found, said
                other = f"{(hour + 12) % 24:02d}:{minute:02d}"
                assert not match("time", other, said, language, strict=True).found, said


@pytest.mark.parametrize("language", LANGUAGES)
def test_strict_mode_hears_every_date_we_say(language):
    r = random.Random(f"{language}-strict")
    for _ in range(300):
        value = value_of("date", r)
        said = spoken.say("date", value, language)
        assert match("date", value, said, language, strict=True).found, (value, said)


@pytest.mark.parametrize("value,heard,how", [
    ("18:30", "साढ़े छह बजे", "half of day missing"),
    ("18:30", "six thirty", "half of day missing"),
    ("06:30", "six thirty", "half of day missing"),
    ("18:30", "I am calling about your delivery at six thirty", "half of day missing"),
    ("18:30", "Good evening, your delivery is at six thirty.", "half of day missing"),
    ("18:30", "शाम को आइए। साढ़े छह बजे", "half of day missing"),  # another sentence
    ("06:30", "शाम को आपकी डिलीवरी घर पर साढ़े छह बजे होगी", "other half of day"),
    ("18:30", "six thirty in the morning", "other half of day"),
    ("06:00", "सुबह दस बजे से शाम छह बजे तक", "other half of day"),
    ("12:30", "रात साढ़े बारह बजे", "other half of day"),
    ("06:30", "18:30", "other half of day"),
    ("18:30", "शाम साढ़े पाँच बजे", "different time"),
])  # fmt: skip
def test_strict_time_needs_its_half_of_the_day(value, heard, how):
    got = match("time", value, heard, "hi-IN", strict=True)
    assert (got.found, got.how) == (False, how)


@pytest.mark.parametrize("value,phrases", [
    ("18:30", "शाम को आपकी डिलीवरी घर पर साढ़े छह बजे होगी|साढ़े छह बजे आइए शाम को|18:30|eighteen thirty|"
              "अठारह बजकर तीस मिनट|6:30 PM on Monday|6:30 PM 25 December|at 630 PM|six thirty P M|6.30 p.m.|"
              "साढ़े छह बजे पीएम|छह तीस पी.एम. है|છ વાગીને ત્રીસ મિનિટ પી એમ છે|इवनिंग में साढ़े छह बजे|"
              "સાંજના સાડા છ વાગ્યે|शाम 6.30 तक|शाम साढ़े छह बजे। साढ़े छह बजे।"),
    ("18:00", "सुबह दस बजे से शाम छह बजे तक"), ("10:00", "सुबह दस बजे से शाम छह बजे तक"),
    ("19:00", "शाम छह से सात बजे"),
    ("04:00", "रात चार बजे"), ("00:30", "रात साढ़े बारह बजे"), ("12:30", "दोपहर साढ़े बारह बजे"),
    ("12:00", "12 noon"), ("00:00", "12:00 midnight"), ("21:00", "nine o clock tonight"),
    ("11:45", "समय ग्यारह बजकर पैंतालीस मिनट ए एम है"), ("16:05", "four o five p.m."),
])  # fmt: skip
def test_strict_time_forms_that_say_the_half(value, phrases):
    for heard in phrases.split("|"):
        assert match("time", value, heard, "hi-IN", strict=True).found, heard


@pytest.mark.parametrize("heard,how", [
    ("नौ एक दो हज़ार सत्ताईस", "month not named"), ("09/01/2027", "month not named"),
    ("शून्य नौ बाय एक बाय दो हज़ार सत्ताईस", "no date"),
    ("September first, twenty twenty seven", "day and month swapped"),
    ("नौ जनवरी", "year missing"), ("नौ जनवरी दो हज़ार छब्बीस", "different date"),
])  # fmt: skip
def test_strict_date_needs_the_month_by_name(heard, how):
    got = match("date", "2027-01-09", heard, "hi-IN", strict=True)
    assert (got.found, got.how) == (False, how)


@pytest.mark.parametrize("value,phrases", [
    ("2027-01-09", "9 जनवरी 2027|the ninth of January twenty twentyseven|January 9, 2027|"
                   "नौ जनुअरी दो हज़ार सत्ताईस"),
    ("2027-10-09", "નવ ઓક્ટોમ્બર બે હજાર સત્તાવીસના રોજ|નવ ઓક્ટોમ્બરે બે હજાર સત્તાવીસ"),
    ("2027-08-03", "तीन आगस्त दो हज़ार सत्ताईस"),
    ("0000-01-09", "नौ जनवरी|नौ जनवरी दो हज़ार सत्ताईस"),  # no year wanted: one that is said does not matter
])  # fmt: skip
def test_strict_date_with_a_named_month(value, phrases):
    for heard in phrases.split("|"):
        assert match("date", value, heard, "hi-IN", strict=True).found, heard


@pytest.mark.parametrize("heard,found", [
    ("twelve thousand four hundred fifty dollars", False), ("$12,450", False), ("12,450 US dollars", False),
    ("बारह हज़ार चार सौ पचास डॉलर", False), ("બાર હજાર ચારસો પચાસ ડોલર", False),
    ("12,450 dollars, sorry, 12,450 rupees", True), ("બાર હજાર ચારસો પચાસ", True), ("₹12,450", True),
])  # fmt: skip
def test_strict_amount_is_not_in_another_currency(heard, found):
    got = match("amount", "12450", heard, "hi-IN", strict=True)
    assert got.found is found and (found or got.how == "other currency")


@pytest.mark.parametrize("value,heard,found", [
    ("MH12PN0086", "कोड एम एच वन टू पी एन झिरो झिरो एट सिक्स आहे", True),
    ("KB47D9", "केबी फोर्टी सेवन डी नाइन", True),
    ("MH12PN0086", "M H one two dash P N dash O O eight six", True), ("MH12PN0086", "MH12PNO086", True),
    ("MH12PN0086", "MH12PN086", False), ("KB47D9", "કેબી ફોર સેવન સેવન ડી નાઇન", False),
])  # fmt: skip
def test_strict_code_spellings(value, heard, found):
    assert match("code", value, heard, "mr-IN", strict=True).found is found


def test_the_default_mode_is_still_loose():
    """The adaptive loop uses it to decide whether to say a value again, not to score."""
    assert match("time", "18:30", "साढ़े छह बजे", "hi-IN").found
    assert match("date", "2027-01-09", "नौ एक दो हज़ार सत्ताईस", "hi-IN").found
    assert match("amount", "12450", "twelve thousand four hundred fifty dollars", "en-IN").found


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("value,heard", [
    ("स्वाती सोनटक्के", "स्वाती सोनटक्केजी"), ("ભાવેશ અંતાણી", "ભાવેશ અંતાણીજી"), ("Rohit Sharma", "Rohit Sharmaji"),
])  # fmt: skip
def test_honorifics_in_both_modes(value, heard, strict):
    assert match("name", value, heard, "hi-IN", strict=strict).found


# ---- every shape a recogniser gives a value that the kit had said in words
#
# These look at texts, never at scores: what the kit sends must match itself, the shapes a recogniser writes
# it in must match too, and the same shapes of another value must not.

BENCH_LINES = [
    Utterance.model_validate({k: v for k, v in json.loads(line).items() if k != "tags"})
    for file in sorted((PROBE.parent / "bench").glob("*.jsonl"))
    for line in file.read_text(encoding="utf-8").splitlines()
]
CLOCK = {
    "hi": ("बजे", "बजकर", "मिनट"), "mr": ("वाजता", "वाजून", "मिनिटे"), "gu": ("વાગ્યે", "વાગીને", "મિનિટે"),
}  # fmt: skip
LETTERS_SAID = {
    lang: dict(zip(LETTERS, names.split(), strict=True)) for lang, names in {
        "hi": "ए बी सी डी ई एफ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड",
        "mr": "ए बी सी डी ई एफ जी एच आय जे के एल एम एन ओ पी क्यू आर एस टी यू व्ही डब्ल्यू एक्स वाय झेड",
        "gu": "એ બી સી ડી ઈ એફ જી એચ આઈ જે કે એલ એમ એન ઓ પી ક્યુ આર એસ ટી યુ વી ડબલ્યુ એક્સ વાય ઝેડ",
    }.items()
}  # fmt: skip
# After "10 वाजता 10 मिनिटे" these make the minutes a span of time, not a part of the clock time.
BEFORE_OR_AFTER = ("आधी", "पूर्वी", "पहले", "बाद", "नंतर", "પછી", "પહેલાં")


def sent_texts(form: int):
    """(utterance, level 1 text, [(kind, value, start, end)]) of every benchmark line, from the policy."""
    caps, context = load_capabilities(), ListenerContext(channel="phone")
    for u in BENCH_LINES:
        forms = dict.fromkeys(range(len(u.spans)), form)
        plan = make_plan(u, context, 1, caps, "sarvam", "bulbul:v3", forms=forms)
        spans = [(u.spans[s.span_index], s) for s in plan.spans if s.handled]
        yield u, plan.text, [(str(c.kind), c.value, s.char_start, s.char_end) for c, s in spans]


def native(text: str, lang: str) -> str:
    return text.translate(NATIVE_DIGITS[f"{lang}-IN"])


def time_shapes(value: str, lang: str) -> list[str]:
    hour, minute = (int(x) for x in value.split(":"))
    h, mm, part = hour % 12 or 12, f"{minute:02d}", spoken.day_part(hour, lang)
    cores = [f"{h}:{mm}", f"{h}.{mm}", f"{h} {mm}", f"{h:02d}:{mm}"]
    out = [value] if hour > 12 or hour == 0 else []
    if lang == "en":
        halves = [part, *(("AM", "am", "a.m.") if hour < 12 else ("PM", "pm", "p.m."))]
        cores += [f"{h}{mm}"] + ([f"{h}-{mm}"] if minute > 12 else []) + ([] if minute else [str(h)])
        cores += [f"{h} oh {minute}", f"{h} o {spoken.EN[minute]}"] if 0 < minute < 10 else []
        said = {15: f"quarter past {h}", 30: f"half past {h}", 45: f"quarter to {h % 12 + 1}"}
        cores += [said[minute]] if minute in said else []
        return out + [f"{c} {half}" for c in cores for half in halves]
    at, past, minutes = CLOCK[lang]
    full = [f"{c} {at}" for c in (cores if minute else [*cores[:2], h])]
    if minute:
        table = spoken.TABLES[lang]
        full += cores[:2]
        full += [f"{h} {past} {minute} {minutes}", f"{h} {at} {minute} {minutes}"]
        full += [f"{h} {past} {minute} {minutes} {at}", f"{h} {past} {table[minute]} {minutes}"]
        full += [f"{table[h]} {past} {minute} {minutes}"]
    full += [native(c, lang) for c in full]
    return out + [f"{part} {c}" for c in full] + [f"{c} {part}" for c in full]


def date_shapes(value: str, lang: str) -> list[str]:
    y, m, d = (int(x) for x in value.split("-"))
    own, english = spoken.MONTHS[lang][m - 1], spoken.MONTHS["en"][m - 1]
    years = [f" {y}", f", {y}", f" {y // 100} {y % 100}"] if y else [""]
    if not d:
        return [f"{name}{year}" for name in (own, english) for year in years[:2]]
    nth = f"{d}" + ("th" if 10 < d < 20 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th"))
    days = [f"{d} {own}", f"{d:02d} {own}", f"{d} {english}", f"{nth} {english}", f"{nth} of {english}"]
    out = [f"{day}{year}" for day in [*days, f"{d} {english[:3]}", f"{english} {nth}"] for year in years]
    out.append(f"{english} {d}, {y}" if y else f"{english} {d}")
    if y and lang != "en":
        out.append(f"{d} {own} {y // 1000} {spoken.WORDS[lang]['thousand']} {y % 1000}")
    return out + [native(x, lang) for x in out[:4]]


def amount_shapes(value: str, lang: str) -> list[str]:
    whole, _, paise = value.partition(".")
    paise = paise.ljust(2, "0") if int(paise or 0) else ""
    rs, ps = spoken.WORDS[lang]["₹"], spoken.WORDS[lang]["paise"]
    out = []
    for n in dict.fromkeys((indian(int(whole)), whole)):
        if not paise:
            out += [f"{n} {rs}", f"₹{n}", f"₹ {n}", f"Rs. {n}", f"{rs} {n}", f"{n} rupees", f"₹{n} {rs}"]
            continue
        p = int(paise)
        out += [f"{n} {rs} {p} {ps}", f"{n} {rs}, {paise} {ps}", f"{n} rupees and {p} paise"]
        out += [f"{n}.{paise} {rs}", f"{n}.{paise} {ps}", f"₹{n}.{paise}", f"₹{n}.{paise} {ps}"]
        out += [f"Rs. {n}.{paise}", f"₹{n} {p} {ps}", f"{rs} {n}.{paise}", f"{rs} {n} {ps} {p}"]
    for size, key in ((10**7, "crore"), (10**5, "lakh")):
        if not paise and int(whole) >= size and int(whole) % (size // 100) == 0:
            short = f"{int(whole) / size:g} {spoken.WORDS[lang][key]}"
            out += [f"{short} {rs}", f"₹{short}"]
            break
    return out + [native(x, lang) for x in out]


def character_shapes(value: str, lang: str) -> list[str]:
    runs = re.findall(r"[A-Z]+|\d+", value)
    out = [value, " ".join(value), "-".join(value), " ".join(runs), "-".join(runs), native(value, lang)]
    out += [" ".join(re.findall("..?", value)), " ".join(re.findall("..?.?", value))]
    out += [spoken.digits(value, said) for said in (lang, "en")] + [spoken.digits(value, "en", doubles=True)]
    if lang != "en" and not value.isdigit():
        say, table = LETTERS_SAID[lang], spoken.TABLES[lang]
        apart = [say.get(c) or table[int(c)] for c in value]
        joined = ["".join(say[c] for c in run) if run.isalpha() else run for run in runs]
        out += [" ".join(apart), " ".join(say.get(c, c) for c in value), " ".join(joined)]
    return out


SHAPES = {
    "time": time_shapes, "date": date_shapes, "amount": amount_shapes, "phone": character_shapes,
    "code": character_shapes, "quantity": lambda v, lang: [v, native(v, lang), spoken.number(v, "en-IN")],
}  # fmt: skip


def other_values(kind: str, value: str) -> set[str]:
    """Values one digit, half a day, a month or a swap away."""
    if kind == "time":
        h, m = (int(x) for x in value.split(":"))
        near = [((h + 12) % 24, m), (h // 12 * 12 + (h + 1) % 12, m)]
        near += [(h, (m + 10) % 60), (h, m // 10 * 10 + (m + 1) % 10)]
        out = {f"{a:02d}:{b:02d}" for a, b in near}
    elif kind == "date":
        y, m, d = (int(x) for x in value.split("-"))
        near = [(y, m % 12 + 1, d)] + ([(y, m, d % 28 + 1)] if d else []) + ([(y + 1, m, d)] if y else [])
        near += [(y, d, m)] if 0 < d <= 12 else []
        out = {f"{a:04d}-{b:02d}-{c:02d}" for a, b, c in near}
    elif kind in ("phone", "code"):
        out = {value[:-1]}
        for i in (0, len(value) // 2, len(value) - 1):
            c = value[i]
            new = str((int(c) + 1) % 10) if c.isdigit() else LETTERS[(LETTERS.index(c) + 1) % 26]
            out.add(value[:i] + new + value[i + 1 :])
    else:
        whole, dot, rest = value.partition(".")
        out = {f"{whole[:i]}{int(whole[i]) % 9 + 1}{whole[i + 1 :]}{dot}{rest}" for i in (0, len(whole) - 1)}
        out.add(f"{whole}0{dot}{rest}")
        if kind == "amount" and int(rest or 0):
            out |= {whole, f"{int(rest)}.{whole[-2:].zfill(2)}", f"{whole}.{(int(rest) + 10) % 99 + 1:02d}"}
    return out - {value}


@pytest.mark.parametrize("form", [0, 1, 2])
def test_every_text_the_kit_sends_matches_its_own_values(form):
    missed = [
        (u.id, strict, kind, value)
        for u, text, spans in sent_texts(form)
        for kind, value, _, _ in spans
        for strict in (False, True)
        if not match(kind, value, text, u.language, strict=strict).found
    ]
    assert len(BENCH_LINES) == 120 and not missed


def test_shapes_of_the_right_value_match_and_of_another_do_not():
    missed, false, tried = [], [], Counter()
    for u, text, spans in sent_texts(0):
        lang = u.language[:2]
        for kind, value, start, end in spans:
            if kind not in SHAPES:
                continue
            head, tail = text[:start], text[end:]
            skip = CLOCK[lang][0] if lang in CLOCK and tail.lstrip().startswith(BEFORE_OR_AFTER) else None
            for shape in dict.fromkeys(SHAPES[kind](value, lang)):
                if kind == "time" and skip and re.search(rf"{skip} [\d०-९૦-૯]+ ", shape):
                    continue
                for strict in (False, True):
                    tried["right"] += 1
                    if not match(kind, value, head + shape + tail, u.language, strict=strict).found:
                        missed.append((u.id, strict, kind, value, shape))
            if match(kind, value, f"{head}-{tail}", u.language, strict=True).found:
                continue  # the line says the same value elsewhere
            for other in other_values(kind, value):
                for shape in dict.fromkeys(SHAPES[kind](other, lang)):
                    if kind == "time" and skip and re.search(rf"{skip} [\d०-९૦-૯]+ ", shape):
                        continue
                    tried["wrong"] += 1
                    if match(kind, value, head + shape + tail, u.language, strict=True).found:
                        false.append((u.id, kind, value, other, shape))
    assert not missed, (len(missed), missed[:5])
    assert not false, (len(false), false[:5])
    assert tried["right"] > 5000 and tried["wrong"] > 10000


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("kind,value,phrases", [
    ("time", "09:15", "9.15 in the morning|9 15 in the morning|915 in the morning|"
                      "9.15 this morning|9-15 a.m."),
    ("time", "16:05", "at 4.05 in the evening|4-0-5 p.m.|at four o five in the evening|4 05 PM"),
    ("time", "18:30", "शाम 6 बचकर 30 मिनट|शाम 6 बज़ कर 30 मिनट|शाम 6.30 तक|शाम साड़े छै बजे तक"),
    ("time", "08:55", "સવારે 8 વાગીએ 55 મિનીટ વાગીએ|સવારે 8 બજ 55 વાગે|સવારે 8 વાડીને 55 મિનીટે આવજો"),
    ("time", "21:05", "रातरी 9 वाजुन 5 मिनिटे"),
    ("amount", "649.90", "649.90 पैसे|₹649.90 पैसे|रुपये 649 पैसे 90|649 रुपये और 90 पैसे|649.9 रुपे"),
    ("amount", "2344.75", "दोन हजार तीनशे चव्वेचाळीस रुपये पंचाहत्तर पैसे|दोन हजार ३०० चव्वेचाळीस रुपये ७५ पैसे|"
                          "टू थाउजंड थ्री हंड्रेड अँड फोर्टी फोर रुपीज अँड सेव्हेंटी फाइव्ह पैसे"),
    ("amount", "99884.87", "नव्व्याण्णव हजार आठशे चौऱ्याऐंशी रुपये सत्त्याऐंशी पैसे|९९,८८४ रुपये ८७ पैसे"),
    ("date", "2027-01-19", "January 19, 20 27|19 जन्वरी दो हज़ार सताईस|19 जानेवरी दोन हजार सतावीस"),
    ("code", "KV9D9S1100", "के व्ही नऊ डी नऊ एस एक एक शून्य शून्य|केव्ही नाईन डी नाईन एस वन वन झिरो झिरो"),
    ("code", "RC55108", "સંદર્ભ આરસી પાંચ પાંચ એક શૂન્ય આઠ"),
    ("address", "फलाट 3, जुने बस स्थानक, हरिपूर",
     "तीस मिनिटे आधी फलाट तीन जुने बसस्थानक हरिपूर येथे पोहोचा"),
    ("address", "पहिला मजला, समर्थ संकुल, बाजार पेठ", "पहिला मजला समर्थ संकुल बाजारपेठ येथे या"),
])  # fmt: skip
def test_shapes_seen_in_pilot_and_loop_transcripts(kind, value, phrases, strict):
    for heard in phrases.split("|"):
        assert match(kind, value, heard, "mr-IN", strict=strict).found, heard


@pytest.mark.parametrize("kind,value,heard", [
    ("time", "10:12", "सुबह 10-12 बजे"), ("time", "09:10", "सुबह 9 से 10 बजे"),  # two hours, not hour and minutes
    ("time", "09:10", "सुबह 9 बजे 10 मिनट पहले"), ("time", "08:55", "સવારે 8 લોકો 55 રૂપિયા"),
    ("time", "09:15", "9.15 lakh in the morning"), ("time", "09:15", "Rs 9.15 in the morning"),
    ("time", "09:15", "9.15 rupees this morning"), ("time", "20:27", "in 2027 in the evening"),
    ("amount", "6.49", "649.90 पैसे"), ("amount", "90.64", "90 रुपये 649 पैसे"),
    ("amount", "649.90", "90 रुपये 649 पैसे"), ("amount", "649.90", "649 रुपये 9 पैसे"),
    ("amount", "0.90", "649.90 पैसे"), ("amount", "90", "649.90 पैसे"),
    ("address", "पहिला मजला, बाजार पेठ", "पहिला मजला, बाजार रस्ता"),
])  # fmt: skip
def test_new_shapes_do_not_reach_too_far(kind, value, heard):
    for strict in (False, True):
        assert not match(kind, value, heard, "hi-IN", strict=strict).found


# ---------------------------------------------------------------- dollars, and amounts the finder misread


@pytest.mark.parametrize("text,want", [
    ("Pay $1,250.54 now", [("amount", "1250.54", "$1,250.54")]),
    ("US$ 500 due", [("amount", "500", "US$ 500")]),
    ("USD 500 and ₹700", [("amount", "500", "USD 500"), ("amount", "700", "₹700")]),
    ("1250 dollars and 54 cents due", [("amount", "1250.54", "1250 dollars and 54 cents")]),
    ("$1.5 million raised", [("amount", "1500000", "$1.5 million")]),
    ("12 डॉलर 50 सेंट दें", [("amount", "12.50", "12 डॉलर 50 सेंट")]),
    ("$500ના બિલ", [("amount", "500", "$500")]),
    ("$5 and 10 per cent off", [("amount", "5", "$5"), ("quantity", "10", "10")]),
    ("50 cents", [("quantity", "50", "50")]),  # no dollar beside it: left as it was
    ("$500-$600", [("amount", "500", "$500"), ("amount", "600", "$600")]),
    ("₹1.5 lakh-₹2.5 lakh", [("amount", "150000", "₹1.5 lakh"), ("amount", "250000", "₹2.5 lakh")]),
    ("Petrol is ₹96.725 a litre", [("amount", "96.725", "₹96.725")]),  # not rounded to paise
    ("₹12.5 only", [("amount", "12.50", "₹12.5")]),
])  # fmt: skip
def test_an_amount_in_dollars_is_found_as_an_amount(text, want):
    assert [(e.kind, e.value, text[e.char_start : e.char_end]) for e in find_entities(text, "en-IN")] == want


@pytest.mark.parametrize("text,want", [
    # a range before what it counts
    ("10-12 people came", [("quantity", "10", "10"), ("quantity", "12", "12")]),
    ("100-150 लोग आए", [("quantity", "100", "100"), ("quantity", "150", "150")]),
    ("10-12 લોકો", [("quantity", "10", "10"), ("quantity", "12", "12")]),
    ("10-12% off", [("quantity", "10", "10"), ("quantity", "12", "12%")]),
    ("₹1-2 lakh", [("amount", "100000", "₹1"), ("amount", "200000", "2 lakh")]),
    ("₹500-700", [("amount", "500", "₹500"), ("amount", "700", "700")]),
    # a code, by its letters or its label
    ("OTP 45-67", [("code", "4567", "45-67")]),
    ("Your code is 10-12", [("code", "1012", "10-12")]),
    ("room 10-12 is free", [("code", "1012", "10-12")]),
    ("reference number 100-150 bags", [("code", "100150", "100-150")]),
    ("कोड 10-12 बताएँ", [("code", "1012", "10-12")]),
    ("KE-22-33 bags", [("code", "KE2233", "KE-22-33")]),
    ("Quote 100-150 for help", [("code", "100150", "100-150")]),
    ("98765-43210 calls", [("phone", "9876543210", "98765-43210")]),
    ("12-10-2027 visit", [("date", "2027-10-12", "12-10-2027")]),
    # one amount, not two
    ("₹1.5 lakh crore deal", [("amount", "1500000000000", "₹1.5 lakh crore")]),
    ("₹2 लाख करोड़ का बजट", [("amount", "2000000000000", "₹2 लाख करोड़")]),
    ("₹50,000 crore", [("amount", "500000000000", "₹50,000 crore")]),
])  # fmt: skip
def test_ranges_and_codes_and_lakh_crore(text, want):
    assert [(e.kind, e.value, text[e.char_start : e.char_end]) for e in find_entities(text, "en-IN")] == want
