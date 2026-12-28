"""The scoring matcher reads a value said in natural speech (docs/natural-speech.md, "Settled", style v3).

Each case is a transcript a recogniser may write: native script, digits, or a mixture. The numbers in the
comments are the rules of that table. None of the wordings has had a native review.
"""

import random
from decimal import Decimal

import pytest

from voice_ai.text import spoken, style_v2, style_v3
from voice_ai.text.entities import find_entities, match

LANGUAGES = ["hi-IN", "mr-IN", "gu-IN", "en-IN"]


def check(kind, value, phrases, language, found, modes=(False, True)):
    for heard in phrases.split("|"):
        for strict in modes:
            got = match(kind, value, heard, language, strict=strict)
            assert got.found is found, (heard, strict, got)
            assert not found or (got.heard and got.heard in heard), (heard, got)


# ---- 1. quantity, decimal: a half or quarter word where the language has one

HALF_WORDS = [
    ("hi-IN", "1.5", "डेढ़ किलो चीनी|डेढ घंटे में|1.5 किलो|1½ किलो"),
    ("hi-IN", "2.5", "ढाई किलो|अढ़ाई किलो"),
    ("hi-IN", "7.5", "साढ़े सात घंटे|साढे सात प्रतिशत|साढ़े 7 किलो|7½ किलो|साढ़ेसात किलो|7.5 किलो"),
    ("hi-IN", "7.25", "सवा सात किलो|सवा 7 किलो"),
    ("hi-IN", "7.75", "पौने आठ किलो|पौने 8 किलो|पौणे आठ किलो"),
    ("hi-IN", "1.25", "सवा किलो आटा|आटा सवा किलो है|सवा"),
    ("hi-IN", "0.5", "आधा किलो|आधे घंटे में|½ किलो"),
    ("hi-IN", "0.25", "पाव किलो|चौथाई किलो"),
    ("hi-IN", "0.75", "पौन किलो|पौना किलो|पौने घंटे में"),
    ("mr-IN", "1.5", "दीड किलो"),
    ("mr-IN", "2.5", "अडीच तास"),
    ("mr-IN", "7.5", "साडेसात टक्के|साडे सात टक्के|साडे 7 टक्के"),
    ("mr-IN", "7.25", "सव्वा सात किलो|सव्वासात किलो|सवा सात किलो"),
    ("mr-IN", "7.75", "पावणे आठ किलो|पावणेआठ किलो|पावणे 8 किलो"),
    ("mr-IN", "1.25", "सव्वा किलो|सवा किलो"),
    ("mr-IN", "0.5", "अर्धा किलो|अर्धी वाटी|अर्ध्या तासात"),
    ("mr-IN", "0.25", "पाव किलो"),
    ("mr-IN", "0.75", "पाऊण किलो|पाउण तास"),
    ("gu-IN", "1.5", "દોઢ કિલો"),
    ("gu-IN", "2.5", "અઢી કલાક"),
    ("gu-IN", "7.5", "સાડા સાત ટકા|સાડાસાત ટકા|સાડા 7 ટકા|સાડા ૭ ટકા"),
    ("gu-IN", "7.25", "સવા સાત કિલો|સવાસાત કિલો"),
    ("gu-IN", "7.75", "પોણા આઠ કિલો|પોણાઆઠ કિલો"),
    ("gu-IN", "1.25", "સવા કિલો"),
    ("gu-IN", "0.5", "અડધો કિલો|અડધું લિટર|અડધા કલાકમાં"),
    ("gu-IN", "0.25", "પા કિલો|પાવ કિલો"),
    ("gu-IN", "0.75", "પોણો કલાક|પોણું લિટર|પોણા કલાકમાં"),
    # English says "point"; "and a half" was a known gap
    ("en-IN", "4.5", "four and a half hours|4 and a half hours|four point five hours|4½ hours|4 ½ hours"),
    ("en-IN", "4.25", "four and a quarter kilos"),
    ("en-IN", "4.75", "four and three quarters|four and three quarter kilos"),
    ("en-IN", "0.5", "zero point five|0.5"),
]


@pytest.mark.parametrize("language,value,phrases", HALF_WORDS)
def test_half_and_quarter_words(language, value, phrases):
    check("quantity", value, phrases, language, True)


@pytest.mark.parametrize("language", LANGUAGES[:3])
def test_every_half_word_of_the_tables_is_read_as_its_own_value_only(language):
    quarters = [f"{n}.{q}" for n in range(1, 99) for q in ("25", "5", "75")]
    for value in quarters:
        said = style_v2.half_words(value, language)
        assert match("quantity", value, f"{said} किलो", language).found, said
        whole, part = value.split(".")
        near = "5" if part != "5" else "25"
        for other in (f"{int(whole) + 1}.{part}", whole, str(int(whole) + 1), f"{whole}.{near}"):
            assert not match("quantity", other, f"{said} किलो", language).found, (said, other)


def test_every_english_half_and_quarter_is_read_as_its_own_value_only():
    """What style v3 says for 1.25 to 98.75, alone and with each magnitude, in both modes."""
    scales = {"": 1, "thousand": 10**3, "lakh": 10**5, "crore": 10**7, "million": 10**6, "billion": 10**9}
    near = {"25": "5", "5": "75", "75": "25"}
    for word, size in scales.items():
        for n in range(1, 99):
            for part, other in near.items():
                if word == "thousand" and part != "5":
                    continue  # not said: "one and a quarter thousand"

                def value(whole, part, size=size):
                    return format((Decimal(f"{whole}.{part}") * size).normalize(), "f")

                written = f"{n}.{part} {word}".strip()
                first = style_v3.forms("quantity", value(n, part), "en-IN", written)[0].text
                assert " and " in first and "point" not in first
                said = f"{first} cars"
                check("quantity", value(n, part), said, "en-IN", True)
                for wrong in (value(n + 1, part), value(n, other), value(n, "0"), value(n + 1, "0")):
                    check("quantity", wrong, said, "en-IN", False)


@pytest.mark.parametrize("language,value,phrases", [
    ("hi-IN", "7.5", "साढ़े आठ किलो|सवा सात किलो|पौने सात किलो|सात किलो"),
    ("hi-IN", "7.75", "पौने सात किलो|साढ़े सात किलो"),
    ("hi-IN", "1.25", "सवा दो किलो|सवा लाख|सवा सौ|सवा बजे"),
    ("hi-IN", "0.25", "दो पाव|तीन चौथाई"),  # two quarters, three quarters
    ("hi-IN", "0.5", "दस मिनट"),
    ("mr-IN", "7.5", "साडेआठ किलो|सव्वासात किलो|पावणेसात किलो"),
    ("mr-IN", "0.5", "तीस मिनिटे आधी या"),  # आधी is "before"
    ("gu-IN", "7.5", "સાડા આઠ કિલો|સવાસાત કિલો"),
    ("gu-IN", "0.75", "પોણા આઠ કિલો"),
    ("en-IN", "4", "four and a half hours|4½ hours"),
    ("en-IN", "4.5", "five and a half hours|four hours and a half day"),
])  # fmt: skip
def test_another_half_or_quarter_is_not_the_value(language, value, phrases):
    check("quantity", value, phrases, language, False)


# ---- 2. quantity, whole: the same words with hundred, thousand, lakh and crore

WITH_MAGNITUDE = [
    ("hi-IN", "150", "डेढ़ सौ गाड़ियाँ"),
    ("hi-IN", "125", "सवा सौ गाड़ियाँ"),
    ("hi-IN", "350", "साढ़े तीन सौ गाड़ियाँ"),
    ("hi-IN", "2500", "ढाई हज़ार गाड़ियाँ|ढाई हजार गाड़ियां|2.5 हज़ार"),
    ("hi-IN", "150000", "डेढ़ लाख गाड़ियाँ|1.5 लाख गाड़ियाँ|1,50,000 गाड़ियाँ|एक लाख पचास हज़ार गाड़ियाँ|1½ लाख"),
    ("hi-IN", "125000", "सवा लाख गाड़ियाँ"),
    ("hi-IN", "175000", "पौने दो लाख गाड़ियाँ"),
    ("hi-IN", "50000", "आधा लाख गाड़ियाँ"),
    ("hi-IN", "35000000", "साढ़े तीन करोड़ लोग|साढ़े 3 करोड़ लोग|3.5 करोड़ लोग"),
    ("mr-IN", "150", "दीडशे गाड्या|दीड शे गाड्या"),
    ("mr-IN", "125", "सव्वाशे गाड्या|सव्वा शे गाड्या"),
    ("mr-IN", "350", "साडेतीनशे गाड्या|साडे तीनशे गाड्या"),
    ("mr-IN", "325", "सव्वा तीनशे गाड्या|सव्वातीनशे गाड्या"),
    ("mr-IN", "275", "पावणे तीनशे गाड्या|पावणेतीनशे गाड्या"),
    ("mr-IN", "2500", "अडीच हजार गाड्या"),
    ("mr-IN", "150000", "दीड लाख गाड्या"),
    ("mr-IN", "125000", "सव्वा लाख गाड्या"),
    ("mr-IN", "75000", "पाऊण लाख गाड्या"),
    ("mr-IN", "35000000", "साडेतीन कोटी लोक|साडे तीन कोटी लोक"),
    ("gu-IN", "150", "દોઢસો ગાડીઓ|દોઢ સો ગાડીઓ"),
    ("gu-IN", "125", "સવાસો ગાડીઓ|સવા સો ગાડીઓ"),
    ("gu-IN", "350", "સાડા ત્રણસો ગાડીઓ|સાડાત્રણસો ગાડીઓ|સાડા ત્રણ સો ગાડીઓ"),
    ("gu-IN", "325", "સવા ત્રણસો ગાડીઓ"),
    ("gu-IN", "275", "પોણા ત્રણસો ગાડીઓ"),
    ("gu-IN", "2500", "અઢી હજાર ગાડીઓ"),
    ("gu-IN", "150000", "દોઢ લાખ ગાડીઓ"),
    ("gu-IN", "125000", "સવા લાખ ગાડીઓ"),
    ("gu-IN", "35000000", "સાડા ત્રણ કરોડ લોકો"),
    ("en-IN", "345000", "three point four five lakh cars|3.45 lakh cars"),
    ("en-IN", "150000", "one and a half lakh cars|one point five lakh cars"),
    ("en-IN", "500000", "half a million cars"),
]


@pytest.mark.parametrize("language,value,phrases", WITH_MAGNITUDE)
def test_half_words_with_a_magnitude(language, value, phrases):
    check("quantity", value, phrases, language, True)
    # an amount says them from a lakh up, and a recogniser may write any of them
    money = {"mr-IN": "रुपये", "gu-IN": "રૂપિયા", "en-IN": "rupees"}.get(language, "रुपये")
    words = "|".join(f"{p.rsplit(' ', 1)[0]} {money}" for p in phrases.split("|") if len(p.split()) > 2)
    if words:
        check("amount", value, words, language, True)


@pytest.mark.parametrize("language,value,phrases", [
    ("hi-IN", "150000", "ढाई लाख गाड़ियाँ|डेढ़ हज़ार गाड़ियाँ|डेढ़ करोड़ गाड़ियाँ"),
    ("hi-IN", "100000", "डेढ़ लाख गाड़ियाँ|सवा लाख गाड़ियाँ|आधा लाख गाड़ियाँ"),
    ("hi-IN", "1.5", "डेढ़ लाख गाड़ियाँ"),
    ("mr-IN", "300", "सव्वा तीनशे गाड्या|साडे तीनशे गाड्या"),
    ("gu-IN", "300", "સાડા ત્રણસો ગાડીઓ|પોણા ત્રણસો ગાડીઓ"),
    ("en-IN", "100000", "one and a half lakh cars"),
])  # fmt: skip
def test_a_magnitude_is_not_dropped(language, value, phrases):
    check("quantity", value, phrases, language, False)


# ---- 3. every other decimal: "point" in all four languages, then one digit at a time

POINT = [
    ("hi-IN", "2.54", "दो पॉइंट पाँच चार किलो|दो पॉईंट पांच चार|दो प्वाइंट पाँच चार|2 पॉइंट 5 4|2 पॉइंट 54|2.54|"
                      "दो पॉइन्ट पाँच चार|दो दशमलव पाँच चार|दो point पाँच चार"),
    ("mr-IN", "2.54", "दोन पॉइंट पाच चार किलो|दोन पॉईंट पाच चार|दोन पूर्णांक पाच चार|दोन दशांश पाच चार|२.५४"),
    ("gu-IN", "2.54", "બે પોઇન્ટ પાંચ ચાર કિલો|બે પોઈન્ટ પાંચ ચાર|બે પૉઇન્ટ પાંચ ચાર|બે પોઇંટ પાંચ ચાર|૨.૫૪|"
                      "બે દશાંશ પાંચ ચાર"),
    ("en-IN", "2.54", "two point five four kilos|2 point 5 4|2.54"),
    ("hi-IN", "0.05", "शून्य पॉइंट शून्य पाँच|ज़ीरो पॉइंट ज़ीरो पाँच"),
]  # fmt: skip


@pytest.mark.parametrize("language,value,phrases", POINT)
def test_point_and_digits(language, value, phrases):
    check("quantity", value, phrases, language, True)


@pytest.mark.parametrize("language,value,phrases", [
    ("hi-IN", "2.54", "दो पॉइंट पाँच पाँच|दो पॉइंट चार पाँच|तीन पॉइंट पाँच चार|दो पॉइंट पाँच"),
    ("hi-IN", "2", "दो पॉइंट पाँच चार"), ("mr-IN", "54", "दोन पॉइंट पाच चार"),
    ("gu-IN", "2.5", "બે પૉઇન્ટ પાંચ ચાર"), ("en-IN", "254", "two point five four"),
])  # fmt: skip
def test_another_decimal_is_not_the_value(language, value, phrases):
    check("quantity", value, phrases, language, False)


# ---- 4. codes: one character at a time, the written separator spoken

SPOKEN_CODE = [
    ("hi-IN", "K E डैश दो F दो L डैश शून्य शून्य सात सात|के ई डैश दो एफ़ दो एल डैश शून्य शून्य सात सात|"
              "के ई हाइफ़न दो एफ दो एल हाइफन शून्य शून्य सात सात|KE डैश 2F2L डैश 0077"),
    ("mr-IN", "के ई डॅश दोन एफ दोन एल डॅश शून्य शून्य सात सात|K E डॅश दोन F दोन L डॅश शून्य शून्य सात सात|"
              "KE डॅश 2F2L डॅश 0077|के ई हायफन दोन एफ दोन एल हायफन शून्य शून्य सात सात"),
    ("gu-IN", "કે ઈ ડેશ બે એફ બે એલ ડેશ શૂન્ય શૂન્ય સાત સાત|K E ડેશ બે F બે L ડેશ શૂન્ય શૂન્ય સાત સાત|"
              "KE ડેશ 2F2L ડેશ 0077|કે ઈ હાઇફન બે એફ બે એલ હાઇફન શૂન્ય શૂન્ય સાત સાત"),
    ("en-IN", "K E dash two F two L dash zero zero seven seven|KE dash 2F2L dash 0077|"
              "k e hyphen two f two l hyphen zero zero seven seven|"
              "K, E, dash, two, F, two, L, dash, zero, zero, seven, seven|"
              "K E slash two F two L dot zero zero seven seven|"
              "K E underscore two F two L underscore zero zero seven seven|K E Dash 2 F 2 L Dash 0 0 7 7"),
]  # fmt: skip


@pytest.mark.parametrize("language,phrases", SPOKEN_CODE)
def test_a_code_with_its_separators_spoken(language, phrases):
    for value in ("KE-2F2L-0077", "KE2F2L0077"):  # as written, and canonical
        check("code", value, phrases, language, True)
        check("code", value, "KE-2F2L-0077|KE 2F2L 0077|KE2F2L0077|KE_2F2L_0077|KE/2F2L.0077", language, True)
        check("code", value, "K E two F two L zero zero seven seven", language, True)
    for wrong in ("KE-2F2L-0078", "KE-2F3L-0077", "KA-2F2L-0077", "KE-2F2L-007"):
        check("code", wrong, phrases, language, False)


def test_dot_in_capitals_is_part_of_a_code():
    check("code", "DOT4821", "DOT 4821|DOT4821|D O T 4821", "en-IN", True)


# ---- 5. a phone number or code is said twice, the second time behind a lead-in

LEAD_IN = {"hi-IN": "फिर से", "mr-IN": "पुन्हा एकदा", "gu-IN": "ફરીથી", "en-IN": "I repeat"}


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_value_said_twice(language):
    r = random.Random(f"{language}-twice")
    lead = LEAD_IN[language]
    for _ in range(100):
        phone = r.choice("6789") + "".join(r.choice("0123456789") for _ in range(9))
        code = "KE" + "".join(r.choice("0123456789FL") for _ in range(6))
        for kind, value in (("phone", phone), ("code", phone), ("code", code), ("code", phone[:4])):
            i = r.randrange(1, len(value))  # one character changed: not the first of a phone number
            wrong = value[:i] + str((int(value[i]) + 1) % 10 if value[i].isdigit() else 3) + value[i + 1 :]
            for form in (lambda v: v, lambda v: spoken.digits(v, language), lambda v: " ".join(v)):
                said, other = form(value), form(wrong)
                for between in (f". {lead}, ", f" {lead} ", f"। {lead} ", f", {lead}: ", ". ", " "):
                    twice = f"{said}{between}{said}"
                    assert match(kind, value, twice, language, strict=True).found, twice
                    assert not match(kind, wrong, twice, language, strict=True).found, twice
                    assert not match(kind, value, f"{other}{between}{other}", language, strict=True).found


@pytest.mark.parametrize("language,heard", [
    ("en-IN", "Call us on nine eight two seven zero one two three four five before Friday. I repeat, "
              "nine eight two seven zero one two three four five."),
    ("en-IN", "Call 98270 12345 before Friday I repeat 98270 12345"),
    ("hi-IN", "हमें नौ आठ दो सात शून्य, एक दो तीन चार पाँच पर कॉल करें। "
              "फिर से, नौ आठ दो सात शून्य, एक दो तीन चार पाँच।"),
    ("mr-IN", "आम्हाला 98270 12345 वर कॉल करा. पुन्हा एकदा, 98270 12345."),
    ("gu-IN", "અમને ૯૮૨૭૦ ૧૨૩૪૫ પર કૉલ કરો. ફરીથી, ૯૮૨૭૦ ૧૨૩૪૫."),
])  # fmt: skip
def test_a_phone_repeated_after_its_sentence(language, heard):
    check("phone", "9827012345", heard, language, True)
    check("phone", "9827012346", heard, language, False)


@pytest.mark.parametrize("heard,found", [
    ("98270 12344. I repeat, 98270 12345", False),  # the sayings contradict each other
    ("98270 12345. I repeat, 98270 12344", True),  # the first saying decides
    ("98270 1234. I repeat, 98270 12345", True),  # one cut short contradicts nothing
    ("Order 4821. I repeat, 98270 12345", True),
    ("फिर से कॉल करें 98270 12345", True),
])
def test_which_saying_decides(heard, found):
    check("phone", "9827012345", heard, "en-IN", found)
    got = match("phone", "9827012345", heard, "en-IN")
    assert found or got.how == "first saying differs"


# ---- 6. parts of the day: 05 to 11 morning, 12 to 16 afternoon, 17 to 19 evening, 20 to 04 night

V3_PARTS = {hour: 0 if 5 <= hour < 12 else 1 if 12 <= hour < 17 else 2 if 17 <= hour < 20 else 3
            for hour in range(24)}  # fmt: skip


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("style", ["plain", "colloquial"])
def test_both_sets_of_day_parts_name_the_same_time(language, style):
    """7. The colloquial clock too: quarter past, half past and quarter to."""
    parts = spoken.DAY_PARTS[language[:2]]
    for hour in range(24):
        for minute in (0, 10, 15, 30, 45):
            value, other = f"{hour:02d}:{minute:02d}", f"{(hour + 12) % 24:02d}:{minute:02d}"
            old = spoken.clock(value, language, style=style)
            new = old.replace(spoken.day_part(hour, language), parts[V3_PARTS[hour]])
            for heard in (old, new):
                check("time", value, heard, language, True)
                check("time", other, heard, language, False)


@pytest.mark.parametrize("language,value,phrases", [
    ("hi-IN", "04:00", "रात चार बजे|सुबह चार बजे|रात 4 बजे"), ("hi-IN", "16:00", "दोपहर चार बजे|शाम चार बजे"),
    ("mr-IN", "04:00", "रात्री चार वाजता|पहाटे चार वाजता"),
    ("mr-IN", "16:00", "दुपारी चार वाजता|संध्याकाळी 4 वाजता"),
    ("gu-IN", "04:00", "રાત્રે ચાર વાગ્યે|સવારે ચાર વાગ્યે"), ("gu-IN", "16:00", "બપોરે ચાર વાગ્યે|સાંજે 4 વાગ્યે"),
    ("en-IN", "04:00", "four at night|four in the morning|4 a.m."),
    ("en-IN", "16:00", "four in the afternoon|four in the evening|4 p.m."),
])  # fmt: skip
def test_four_o_clock_under_either_name(language, value, phrases):
    check("time", value, phrases, language, True)
    check("time", {"04:00": "16:00", "16:00": "04:00"}[value], phrases, language, False)


@pytest.mark.parametrize("value,phrases", [
    ("06:00", "शाम छह बजे|दोपहर छह बजे"), ("18:00", "सुबह छह बजे"), ("20:00", "सुबह आठ बजे"),
    ("08:00", "रात आठ बजे"), ("00:00", "दोपहर बारह बजे"), ("12:00", "रात बारह बजे"),
])  # fmt: skip
def test_the_other_half_of_the_day_is_still_a_miss(value, phrases):
    check("time", value, phrases, "hi-IN", False)


# ---- 7. the colloquial clock, in the shapes a recogniser writes

COLLOQUIAL = [
    ("hi-IN", "18:45", "शाम पौने सात बजे|शाम पौने 7 बजे|शाम पौणे सात बजे|पौने सात बजे शाम को"),
    ("hi-IN", "18:15", "शाम सवा छह बजे|शाम सवा छः बजे|शाम सवा 6 बजे"),
    ("hi-IN", "18:30", "शाम साढ़े छह बजे|शाम साढ़े 6 बजे|शाम साढ़ेछह बजे"),
    ("mr-IN", "18:45", "संध्याकाळी पावणे सात वाजता|संध्याकाळी पावणेसात वाजता"),
    ("mr-IN", "18:15", "संध्याकाळी सव्वा सहा वाजता|संध्याकाळी सव्वासहा वाजता"),
    ("mr-IN", "18:30", "संध्याकाळी साडेसहा वाजता|संध्याकाळी साडे सहा वाजता"),
    ("gu-IN", "18:45", "સાંજે પોણા સાત વાગ્યે|સાંજે પોણાસાત વાગ્યે|સાંજે પોણા 7 વાગ્યે"),
    ("gu-IN", "18:15", "સાંજે સવા છ વાગ્યે|સાંજે સવાછ વાગ્યે"),
    ("gu-IN", "18:30", "સાંજે સાડા છ વાગ્યે|સાંજે સાડાછ વાગ્યે"),
    ("en-IN", "18:45", "quarter to seven in the evening|a quarter to 7 in the evening|Quarter to seven p.m."),
    ("en-IN", "18:15", "quarter past six in the evening"),
    ("en-IN", "18:30", "half past six in the evening|half past 6 p.m."),
]


@pytest.mark.parametrize("language,value,phrases", COLLOQUIAL)
def test_colloquial_clock(language, value, phrases):
    check("time", value, phrases, language, True)
    hour, minute = value.split(":")
    for wrong in (f"17:{minute}", f"19:{minute}", f"06:{minute}", "18:00", "18:20"):
        check("time", wrong, phrases, language, False)


def test_quarter_to_six_is_not_quarter_to_seven():
    check("time", "18:45", "शाम पौने छह बजे|शाम पौने आठ बजे|quarter to six in the evening", "hi-IN", False)


# ---- 8. dollars and cents: the unit and the sub-unit from the symbol

DOLLARS = [
    ("en-IN", "one thousand two hundred fifty dollars and fifty four cents|"
              "1,250 dollars and 54 cents|$1,250.54|USD 1250.54|US$1,250.54|"
              "one thousand two hundred and fifty dollars, fifty four cents|"
              "1250.54 dollars|1,250.54 US dollars"),
    ("hi-IN", "एक हज़ार दो सौ पचास डॉलर चौवन सेंट|1,250 डॉलर 54 सेंट|एक हज़ार दो सौ पचास डॉलर और चौवन सेंट्स|"
              "बारह सौ पचास डालर चौवन सेन्ट"),
    ("mr-IN", "एक हजार दोनशे पन्नास डॉलर चोपन्न सेंट|१,२५० डॉलर ५४ सेंट|1250 डॉलर्स आणि 54 सेंट्स"),
    ("gu-IN", "એક હજાર બસો પચાસ ડોલર ચોપન સેન્ટ|૧,૨૫૦ ડૉલર ૫૪ સેન્ટ|એક હજાર બસો પચાસ ડૉલર અને ચોપન સેન્ટ્સ"),
]  # fmt: skip


@pytest.mark.parametrize("language,phrases", DOLLARS)
def test_dollars_and_cents(language, phrases):
    check("amount", "1250.54", phrases, language, True, modes=(False,))
    for wanted in ("$1250.54", "USD 1250.54", "$1,250.54"):
        check("amount", wanted, phrases, language, True)
    for wrong in ("$1250", "$54", "$1250.45", "$1251.54", "$0.54"):
        check("amount", wrong, phrases, language, False)
    for heard in phrases.split("|"):  # a plain value is in rupees, and strict mode tells the two apart
        got = match("amount", "1250.54", heard, language, strict=True)
        assert (got.found, got.how) == (False, "other currency"), heard


def test_rupees_are_not_dollars():
    check("amount", "$1250.54", "1,250 rupees and 54 paise|₹1,250.54", "en-IN", False, modes=(True,))
    check("amount", "1250.54", "1,250 rupees and 54 paise|₹1,250.54", "en-IN", True)
    check("amount", "60.15", "60 rupees 15 cents", "en-IN", False)  # a misreading heard from eleven_v3
    check("amount", "$0.54", "fifty four cents|54 सेंट", "en-IN", True)
    check("amount", "$1250", "$1,250|1,250 dollars|1250", "en-IN", True)
    check("amount", "$12", "₹12 for the centre", "en-IN", False, modes=(True,))


# ---- an amount from a lakh up has the half and quarter words too


@pytest.mark.parametrize("language,keys", [
    ("hi-IN", ("lakh", "crore")), ("mr-IN", ("lakh", "crore")), ("gu-IN", ("lakh", "crore")),
    ("en-IN", ("lakh", "crore", "million", "billion")),
])  # fmt: skip
def test_every_half_and_quarter_amount_is_read_as_its_own_value_only(language, keys):
    near = {"25": "5", "5": "75", "75": "25"}
    sizes = {"lakh": 10**5, "crore": 10**7, "million": 10**6, "billion": 10**9}
    for key in keys:
        western = key in ("million", "billion")
        sign = "$" if western else ""
        options = style_v3.Options(number_system="million" if western else "auto")

        def value(whole, part, size=sizes[key], sign=sign):
            return sign + format((Decimal(f"{whole}.{part}") * size).normalize(), "f")

        for n in range(1, 99):
            for part, other in near.items():
                want = value(n, part)
                figures = want.lstrip("$")
                said, standard, *_ = style_v3.forms("amount", figures, language, want, options=options)
                assert said.text != standard.text  # the half word first, standard notation after a miss
                wrong = (value(n + 1, part), value(n, other), value(n, "0"), value(n + 1, "0"))
                for strict in (False, True):
                    assert match("amount", want, said.text, language, strict=strict).found, said.text
                    for v in wrong:
                        assert not match("amount", v, said.text, language, strict=strict).found, v


# ---- a range carries both its numbers, and "₹1-2 lakh" is not one rupee


@pytest.mark.parametrize("language,phrases", [
    ("en-IN", "one to two lakh rupees|₹1-2 lakh|1 to 2 lakh rupees|one lakh to two lakh rupees|"
              "₹1 lakh to ₹2 lakh"),
    ("hi-IN", "एक से दो लाख रुपये|1 से 2 लाख रुपये|₹1-2 लाख|एक लाख से दो लाख रुपये"),
    ("mr-IN", "एक ते दोन लाख रुपये|₹1 ते 2 लाख"), ("gu-IN", "એક થી બે લાખ રૂપિયા|₹1 થી 2 લાખ"),
])  # fmt: skip
def test_both_ends_of_a_range(language, phrases):
    for value in ("100000", "200000"):
        check("amount", value, phrases, language, True)
    for wrong in ("1", "2", "12", "150000", "300000", "1000"):
        check("amount", wrong, phrases, language, False)


def test_other_ranges():
    check("amount", "500", "five hundred to seven hundred rupees|₹500-700|₹500 to 700", "en-IN", True)
    check("amount", "700", "five hundred to seven hundred rupees|₹500-700|₹500 to 700", "en-IN", True)
    check("amount", "$500", "five hundred to seven hundred dollars|$500-700", "en-IN", True)
    check("amount", "50000", "fifty thousand to one lakh rupees|₹50,000 to 1 lakh", "en-IN", True)
    check("quantity", "10", "ten to twelve percent|10-12%|दस से बारह प्रतिशत", "en-IN", True)
    check("quantity", "100000", "one to two lakh people|1-2 lakh people", "en-IN", True)
    check("amount", "500", "seven hundred rupees to 500 people", "en-IN", False)


def test_ranges_of_hours_and_days():
    evening = "five to seven in the evening|5-7 PM|from 5 to 7 PM|शाम पाँच से सात बजे|સાંજે પાંચ થી સાત વાગ્યે"
    check("time", "17:00", evening, "en-IN", True)
    check("time", "19:00", evening, "en-IN", True)
    for wrong in ("06:00", "18:00", "18:55"):
        check("time", wrong, evening, "en-IN", False)
    # "शाम पाँच से सात बजे": the default mode takes "सात बजे" for either half of the day, strict mode does not.
    for wrong in ("05:00", "07:00"):
        check("time", wrong, evening, "en-IN", False, modes=(True,))
        check("time", wrong, "five to seven in the evening|5-7 PM", "en-IN", False)
    day = "eleven in the morning to two in the afternoon|सुबह ग्यारह से दोपहर दो बजे"
    check("time", "11:00", day, "en-IN", True)
    check("time", "14:00", day, "en-IN", True)
    for wrong in ("02:00", "23:00"):
        check("time", wrong, day, "en-IN", False)
    check("time", "20:00", "twenty to seven in the evening", "en-IN", False)
    check("time", "18:45", "quarter to seven in the evening", "en-IN", True)
    days = "tenth to twelfth January|10-12 January|दस से बारह जनवरी"
    check("date", "0000-01-10", days, "en-IN", True)
    check("date", "0000-01-12", days, "en-IN", True)
    check("date", "0000-01-11", days, "en-IN", False)


def test_lakh_crore_is_one_number():
    said = ("one lakh fifty thousand crore rupees|₹1.5 lakh crore|1.5 lakh crore rupees|"
            "एक लाख पचास हज़ार करोड़ रुपये")  # fmt: skip
    check("amount", "1500000000000", said, "en-IN", True)
    for wrong in ("150000", "10000000", "15000000", "1000000000000"):
        check("amount", wrong, said, "en-IN", False)
    check("amount", "500000000000", "fifty thousand crore rupees|₹50,000 crore", "en-IN", True)


# ---- an ending on the rupees or the paise does not hide the amount


@pytest.mark.parametrize("language,value,phrases", [
    ("mr-IN", "12.50", "बारा रुपये पन्नास पैशांना|बारा रुपये पन्नास पैशांचे|बारा रुपये पन्नास पैशांपर्यंत|"
                       "बारा रुपये पन्नास पैशांपेक्षा|१२ रुपये ५० पैशांत"),
    ("gu-IN", "12.50", "બાર રૂપિયા પચાસ પૈસાના|બાર રૂપિયા પચાસ પૈસામાં|૧૨ રૂપિયા ૫૦ પૈસાનો"),
    ("mr-IN", "500", "पाचशे रुपयांना|पाचशे रुपयांनी|पाचशे रुपयांत|500 रुपयांपर्यंत"),
])  # fmt: skip
def test_an_amount_with_an_ending(language, value, phrases):
    check("amount", value, phrases, language, True)
    for wrong in ("12", "50", "0.50", "12.05", "5", "501"):
        check("amount", wrong, phrases, language, False)


# ---- 9. English number words in the western system


@pytest.mark.parametrize("value,phrases", [
    ("345000", "three hundred forty five thousand|three hundred and forty five thousand|"
               "345 thousand|345,000"),
    ("1250000", "one million two hundred fifty thousand|one million two hundred and fifty thousand|"
                "1.25 million|one point two five million|1 million 250 thousand|1,250,000|12.5 lakh"),
    ("3450000", "three million four hundred fifty thousand|3.45 million"),
    ("2000000000", "two billion"),
])  # fmt: skip
def test_western_number_words(value, phrases):
    check("quantity", value, phrases, "en-IN", True)
    money = "|".join(f"{p} dollars" for p in phrases.split("|"))
    check("amount", f"${value}", money, "en-IN", True)
    check("amount", value, "|".join(f"{p} rupees" for p in phrases.split("|")), "en-IN", True)
    for wrong in ("345", "1", "1000000", "250000", "3000000", "2"):
        check("quantity", wrong, phrases, "en-IN", False)


def test_a_million_in_the_indian_scripts():
    check("quantity", "1250000", "एक मिलियन दो सौ पचास हज़ार|1.25 मिलियन", "hi-IN", True)
    check("quantity", "2000000", "બે મિલિયન", "gu-IN", True)
    check("quantity", "1500000000", "एक पॉइंट पाँच अरब लोग|1.5 अब्ज लोक|દોઢ અબજ લોકો", "hi-IN", True)


# ---- added on 28 Dec, 22:40: a clock word with an ending, ranges with minutes, a shared "lakh crore"


@pytest.mark.parametrize("language, value, heard", [
    ("mr-IN", "17:00", "संध्याकाळी पाच वाजेपर्यंत"),
    ("mr-IN", "17:00", "संध्याकाळी 5 वाजेपर्यंत"),
    ("gu-IN", "17:00", "સાંજે પાંચ વાગ્યાથી"),
    ("gu-IN", "17:00", "સાંજે 5 વાગ્યાથી"),
    ("en-IN", "10:00", "ten to eleven thirty in the morning"),
    ("en-IN", "10:30", "ten thirty to eleven thirty in the morning"),
    ("hi-IN", "10:30", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट"),
])  # fmt: skip
def test_time_whole_hours_with_an_ending_and_ranges_with_minutes(language, value, heard):
    check("time", value, heard, language, True)
    hour = int(value[:2])
    check("time", f"{hour + 1:02d}:45", heard, language, False)


@pytest.mark.parametrize("language, heard", [
    ("hi-IN", "डेढ़ से ढाई लाख करोड़ रुपये"),
    ("mr-IN", "दीड ते अडीच लाख कोटी रुपये"),
    ("gu-IN", "દોઢ થી અઢી લાખ કરોડ રૂપિયા"),
    ("en-IN", "one and a half to two and a half lakh crore rupees"),
])  # fmt: skip
def test_amount_range_that_shares_lakh_crore(language, heard):
    check("amount", "1500000000000", heard, language, True)
    check("amount", "2500000000000", heard, language, True)
    check("amount", "150000", heard, language, False)


# ---- added on 29 Dec: a range that falls, a trillion, and what the value finder reads


def test_a_range_that_falls():
    said = "seven hundred to five hundred rupees|₹700-500|सात सौ से पाँच सौ रुपये"
    check("amount", "700", said, "en-IN", True)
    check("amount", "500", said, "en-IN", True)
    for wrong in ("7", "5", "600", "1200"):
        check("amount", wrong, said, "en-IN", False)
    check("amount", "200000", "two to one lakh rupees", "en-IN", True)
    check("amount", "2", "two to one lakh rupees", "en-IN", False)
    check("amount", "600000", "6-5 लाख रुपये", "hi-IN", False)  # a recogniser's 6.5
    check("amount", "500", "seven hundred rupees to 500 people", "en-IN", False)


def test_a_trillion():
    said = ("one and a half trillion dollars|$1.5 trillion|डेढ़ लाख करोड़ डॉलर|दीड लाख कोटी डॉलर|"
            "દોઢ લાખ કરોડ ડૉલર")  # fmt: skip
    check("amount", "$1500000000000", said, "en-IN", True)
    for wrong in ("$1500000000", "$1.5", "$1000000000000"):
        check("amount", wrong, said, "en-IN", False)


@pytest.mark.parametrize("language, text, found", [
    ("mr-IN", "₹2.5 लाख कोटींचे", [("amount", "2500000000000")]),
    ("mr-IN", "₹2.5 कोटींची", [("amount", "25000000")]),
    ("en-IN", "$1.5 trillion", [("amount", "1500000000000")]),
    ("hi-IN", "शाम 5-7 आएँ", [("time", "17:00"), ("time", "19:00")]),
    ("mr-IN", "संध्याकाळी 5-7 या", [("time", "17:00"), ("time", "19:00")]),
    ("gu-IN", "સાંજે 5-7 આવો", [("time", "17:00"), ("time", "19:00")]),
    ("en-IN", "₹700-500", [("amount", "700"), ("amount", "500")]),
    ("en-IN", "10-12°C", [("quantity", "10"), ("quantity", "12")]),
    ("en-IN", "between 10-12", [("quantity", "10"), ("quantity", "12")]),
    ("en-IN", "room 10-12", [("code", "1012")]),
    ("en-IN", "Mon-Fri", []),
])  # fmt: skip
def test_the_value_finder(language, text, found):
    assert [(e.kind, e.value) for e in find_entities(text, language)] == found


@pytest.mark.parametrize("language, value, heard", [
    ("mr-IN", "10:30", "सकाळी दहा वाजून तीस मिनिटांनंतर"),
    ("mr-IN", "17:07", "संध्याकाळी पाच वाजून सात मिनिटांपर्यंत"),
    ("mr-IN", "10:00", "सकाळी दहा वाजल्यानंतर|सकाळी दहा वाजण्यापूर्वी"),
    ("gu-IN", "10:30", "સવારે દસ વાગીને ત્રીસ મિનિટ પછી|સવારે દસ વાગીને ત્રીસ મિનિટથી"),
    ("gu-IN", "10:00", "સવારે દસ વાગ્યા પહેલાં"),
])  # fmt: skip
def test_time_before_a_word_for_after_before_until_or_from(language, value, heard):
    check("time", value, heard, language, True)
    check("time", "12:45", heard, language, False)
