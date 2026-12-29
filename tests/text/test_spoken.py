from functools import partial

import pytest

from natspeak.text import spoken
from natspeak.text.normalize import normalize, spoken_tokens
from natspeak.text.tokens import tokenize_words

# The cases of this file are style v1, which the stored benchmark runs were made in.
normalize = partial(normalize, style="v1")
LANGUAGES = ["hi-IN", "mr-IN", "gu-IN", "en-IN"]


@pytest.mark.parametrize("code", ["hi", "mr", "gu", "en"])
def test_number_tables_complete(code):
    table = spoken.TABLES[code]
    assert len(table) == 100 and len(set(table)) == 100


@pytest.mark.parametrize("language", LANGUAGES)
def test_cardinals_are_distinct(language):
    assert len({spoken.cardinal(n, language) for n in range(10_000)}) == 10_000


@pytest.mark.parametrize(
    "n,language,want",
    [
        (125000, "en-IN", "one lakh twenty five thousand"),
        (105, "en-IN", "one hundred and five"),
        (250, "gu-IN", "બસો પચાસ"),
        (100, "gu-IN", "સો"),
        (1100, "gu-IN", "એક હજાર એકસો"),
        (10_000_000, "hi-IN", "एक करोड़"),
        (99_99_99_999, "en-IN", None),
    ],
)
def test_cardinal(n, language, want):
    said = spoken.cardinal(n, language)
    assert said == want if want else said.startswith("ninety nine crore ninety nine lakh")


def test_cardinal_range():
    with pytest.raises(ValueError):
        spoken.cardinal(1_000_000_000, "hi-IN")


@pytest.mark.parametrize(
    "kind,value,language,want",
    [
        ("amount", "12450.50", "hi-IN", "बारह हज़ार चार सौ पचास रुपये पचास पैसे"),
        ("amount", "1", "en-IN", "one rupee"),
        ("amount", "0.01", "gu-IN", "એક પૈસો"),
        ("date", "2026-08-15", "en-IN", "fifteenth August twenty twenty six"),
        ("date", "0000-08-15", "mr-IN", "पंधरा ऑगस्ट"),
        ("date", "2026-08-00", "hi-IN", "अगस्त दो हज़ार छब्बीस"),
        ("time", "17:30", "hi-IN", "शाम पाँच बजकर तीस मिनट"),
        ("time", "00:00", "gu-IN", "રાત્રે બાર વાગ્યે"),
        ("time", "09:05", "en-IN", "nine oh five in the morning"),
        ("phone", "9876543210", "en-IN", "nine eight seven six five, four three two one zero"),
        ("code", "AB12", "hi-IN", "A B एक दो"),
        ("quantity", "2.5", "mr-IN", "दोन पूर्णांक पाच"),
        ("name", "Meera Joshi", "hi-IN", "Meera Joshi"),
    ],
)
def test_say(kind, value, language, want):
    assert spoken.say(kind, value, language) == want


@pytest.mark.parametrize(
    "t,language,want",
    [
        ("17:30", "hi-IN", "शाम साढ़े पाँच बजे"),
        ("13:30", "gu-IN", "બપોરે દોઢ વાગ્યે"),
        ("09:45", "mr-IN", "सकाळी पावणे दहा वाजता"),
        ("14:30", "mr-IN", "दुपारी अडीच वाजता"),
        ("17:15", "en-IN", "quarter past five in the evening"),
    ],
)
def test_colloquial_clock(t, language, want):
    assert spoken.clock(t, language, style="colloquial") == want


def test_amount_digit_style_and_percent():
    assert spoken.amount("450", "en-IN", style="digits") == "four five zero rupees"
    assert spoken.percent("12.5", "hi-IN") == "बारह दशमलव पाँच प्रतिशत"


@pytest.mark.parametrize(
    "bad", [("date", "15/08/2026"), ("time", "25:00"), ("amount", "1.234"), ("colour", "red")]
)
def test_bad_values_are_refused(bad):
    with pytest.raises(ValueError):
        spoken.say(*bad, "hi-IN")


@pytest.mark.parametrize(
    "text,language,want",
    [
        ("9.30 बजे आइए", "hi-IN", "नौ बजकर तीस मिनट आइए"),  # a time written with a dot
        ("A4 पेपर", "hi-IN", "A four पेपर"),  # a letter written onto a number
        ("Rs. 500.50 बाकी", "hi-IN", "पाँच सौ रुपये पचास पैसे बाकी"),
        ("रु. 5 लाख", "mr-IN", "पाच लाख रुपये"),
        ("₹1,25,000", "gu-IN", "એક લાખ પચ્ચીસ હજાર રૂપિયા"),
        ("૧૫% છૂટ", "gu-IN", "પંદર ટકા છૂટ"),
        ("15/08/2026", "gu-IN", "પંદર ઑગસ્ટ બે હજાર છવ્વીસ"),
        ("10:30 વાગ્યે", "gu-IN", "દસ વાગીને ત્રીસ મિનિટે"),
        ("by 5:30 pm", "en-IN", "by five thirty pm"),
        ("at 17:45", "en-IN", "at five forty five in the evening"),
        ("17:00 बजे", "hi-IN", "शाम पाँच बजे"),
        ("Dr. Rao, ₹1 only", "en-IN", "Doctor Rao, one rupee only"),
        ("OTP 0042", "en-IN", "OTP zero zero four two"),
    ],
)
def test_normalize_new_forms(text, language, want):
    assert normalize(text, language).text == want


def test_normalize_phone_numbers():
    want = "नौ आठ सात छह पाँच, चार तीन दो एक शून्य"
    assert normalize("9876543210", "hi-IN").text == want
    assert normalize("+91 98765 43210", "hi-IN").text == "प्लस नौ एक " + want.replace(",", "")


@pytest.mark.parametrize("language", LANGUAGES)
def test_one_spoken_token_per_token(language):
    text = "Dr. A4 Rs. 5 लाख, +91-98765-43210, ₹12.50, 10:30 बजे, 9.30 वाजता, રૂ. 500, ૧૫/૦૮/૨૦૨૬, MH12AB1234."
    said = spoken_tokens(text, language)
    assert [(t.char_start, t.char_end) for t in said] == [(a, b) for _, a, b in tokenize_words(text)]
    assert all(t.text.strip() for t in said)


@pytest.mark.parametrize(
    "text,language,want",
    [
        # found by review: currency word, two decimals and lakh or crore
        ("Rs. 12.50 lakh", "en-IN", "twelve point five zero lakh rupees"),
        ("Rs 1.25 crore", "en-IN", "one point two five crore rupees"),
        ("रु. 12.50 लाख", "hi-IN", "बारह दशमलव पाँच शून्य लाख रुपये"),
        ("રૂ. 12.50 લાખ", "gu-IN", "બાર પોઇન્ટ પાંચ શૂન્ય લાખ રૂપિયા"),
        # endings stay on their number, ordinals stay as written
        ("10वीं किस्त", "hi-IN", "दसवीं किस्त"),
        ("5वें दिन", "hi-IN", "पाँचवें दिन"),
        ("10वी", "mr-IN", "दहावी"),
        ("5व्या दिवशी", "mr-IN", "पाचव्या दिवशी"),
        ("25ला", "mr-IN", "पंचवीसला"),
        ("10મી તારીખે", "gu-IN", "દસમી તારીખે"),
        ("the 1st and 2nd EMI", "en-IN", "the 1st and 2nd EMI"),
        ("Pay by 2nd March", "en-IN", "Pay by 2nd March"),
        # dotted time before am or pm
        ("Call at 9.30 am", "en-IN", "Call at nine thirty am"),
        ("5.30 PM", "en-IN", "five thirty PM"),
        ("at 9.30 p.m.", "en-IN", "at nine thirty p.m."),
        ("9.30 AM", "hi-IN", "नौ बजकर तीस मिनट AM"),
    ],
)
def test_reviewed_normalize_forms(text, language, want):
    assert normalize(text, language).text == want
