import random

import pytest

from voice_ai.text import spoken
from voice_ai.text.entities import Entity, find_entities, match, name_similarity
from voice_ai.text.normalize import normalize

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
