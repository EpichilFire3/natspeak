"""Short written forms in natural speech: ₹1.2 Cr, 1ला, -₹500, 5-Jan-2026, e-mail addresses, card endings."""

from __future__ import annotations

import pytest

from natspeak.adapt.capabilities import load_capabilities
from natspeak.adapt.models import ListenerContext
from natspeak.adapt.policy import make_plan
from natspeak.contracts import CriticalSpan, Utterance
from natspeak.text.normalize import normalize

HI, MR, GU, EN = "hi-IN", "mr-IN", "gu-IN", "en-IN"


def free(text, language):
    return normalize(text, language, repeat=False).text


@pytest.mark.parametrize("language, written, said", [
    (EN, "a loan of ₹1.2 Cr is approved", "a loan of one crore twenty lakh rupees is approved"),
    (EN, "₹5L", "five lakh rupees"),
    (EN, "₹50k", "fifty thousand rupees"),
    (EN, "₹50k/month", "fifty thousand rupees/month"),
    (EN, "₹1.5L", "one and a half lakh rupees"),
    (EN, "₹150K", "one and a half lakh rupees"),  # not the code 150K
    (EN, "$3.5M", "three and a half million dollars"),
    (EN, "5L rupees", "five lakh rupees"),
    (EN, "₹5L-10L", "five lakh to ten lakh rupees"),
    (EN, "₹5-10L", "five to ten lakh rupees"),
    (HI, "₹1.2 Cr का लोन", "एक करोड़ बीस लाख रुपये का लोन"),
    (HI, "₹50k", "पचास हज़ार रुपये"),
    (MR, "₹1.2 Cr", "एक कोटी वीस लाख रुपये"),
    (MR, "₹5Lचे कर्ज", "पाच लाख रुपयांचे कर्ज"),
    (GU, "₹1.2 Cr", "એક કરોડ વીસ લાખ રૂપિયા"),
])  # fmt: skip
def test_a_short_magnitude_is_part_of_the_amount(language, written, said):
    assert free(written, language) == said


@pytest.mark.parametrize(
    "written, said",
    [
        ("5L milk", "five L milk"),  # litres
        ("₹50 per L", "fifty rupees per L"),
        ("₹5 London", "five rupees London"),
        ("Rs. 5,000.00 Cr", "five thousand rupees Cr"),  # a credit on a bank statement
    ],
)
def test_other_letters_after_a_number_are_not_a_magnitude(written, said):
    assert free(written, EN) == said


@pytest.mark.parametrize("marked", ["₹1.2 Cr", "₹1.2"])
def test_a_marked_amount_takes_its_short_magnitude(marked):
    text = "Loan of ₹1.2 Cr approved"
    start = text.index(marked)
    span = CriticalSpan(kind="amount", value="12000000", char_start=start, char_end=start + len(marked))
    line = Utterance(id="r", language=EN, text=text, spans=[span])
    plan = make_plan(line, ListenerContext(), 1, load_capabilities(), "sarvam", "bulbul:v4-flash")
    said = " ".join(plan.text.replace(",", " ").split())
    assert "one crore twenty lakh rupees" in said and "Cr" not in said


@pytest.mark.parametrize("language, written, said", [
    (HI, "1ला नंबर", "पहला नंबर"),
    (HI, "3री मंज़िल", "तीसरी मंज़िल"),
    (HI, "१ला", "पहला"),
    (HI, "6ठी", "छठी"),
    (HI, "5वीं", "पाँचवीं"),
    (MR, "1ला मजला", "पहिला मजला"),
    (MR, "2रा मजला", "दुसरा मजला"),
    (MR, "2\u0931्या मजल्यावर", "दुस\u0931्या मजल्यावर"),
    (MR, "2र्\u200dया मजल्यावर", "दुस\u0931्या मजल्यावर"),
    (MR, "25ला", "पंचवीसला"),
    (GU, "1લા માળે આવો", "પહેલા માળે આવો"),
    (GU, "1લી જાન્યુઆરી 2027", "પહેલી જાન્યુઆરી બે હજાર સત્તાવીસ"),
    (GU, "4થી તારીખે", "ચોથી તારીખે"),
    (GU, "4થી 6 વાગ્યે", "ચાર થી છ વાગ્યે"),  # from four to six
])  # fmt: skip
def test_first_to_sixth_have_words_of_their_own(language, written, said):
    assert free(written, language) == said


def test_an_ending_that_makes_no_ordinal_is_left_alone():
    assert "पहिला" not in free("दुपारी 1ला या", MR)  # at one o'clock
    assert "ત્રીજી" not in free("3જી નેટવર્ક", GU)  # 3G
    assert "पहला" not in free("₹1ला", HI)


@pytest.mark.parametrize(
    "language, written, said",
    [
        (EN, "Balance is -₹500", "Balance is minus five hundred rupees"),
        (EN, "₹-500", "minus five hundred rupees"),
        (HI, "-₹500", "माइनस पाँच सौ रुपये"),
        (MR, "-₹500", "मायनस पाचशे रुपये"),
        (GU, "-₹500", "માઇનસ પાંચસો રૂપિયા"),
        (EN, "₹500-₹700", "five hundred to seven hundred rupees"),
        (EN, "₹500 -₹700", "five hundred to seven hundred rupees"),
    ],
)
def test_a_minus_before_an_amount(language, written, said):
    assert free(written, language) == said


@pytest.mark.parametrize(
    "language, written, said",
    [
        (EN, "Due 5-Jan-2026", "Due fifth January twenty twenty six"),
        (EN, "05-JAN-26", "fifth January twenty twenty six"),
        (HI, "5-Jan-2026 को", "पाँच जनवरी दो हज़ार छब्बीस को"),
        (EN, "5-Foo-2026", "five-Foo-two thousand and twenty six"),
    ],
)
def test_a_date_with_a_short_month_name(language, written, said):
    assert free(written, language) == said


@pytest.mark.parametrize(
    "language, written, said",
    [
        (EN, "Write to ravi92@gmail.com.", "Write to ravi nine two at the rate gmail dot com."),
        (EN, "a.b_7@co-op.co.in", "a dot b underscore seven at the rate co dash op dot co dot in"),
        (EN, "98@ybl", "nine eight at the rate ybl"),  # a UPI id
        (HI, "ravi92@gmail.com पर", "ravi नौ दो ऐट द रेट gmail डॉट com पर"),
        (EN, "2 bags@Rs.50", "two bags@fifty rupees"),
    ],
)
def test_an_email_address_is_said_in_full(language, written, said):
    assert free(written, language) == said


@pytest.mark.parametrize(
    "language, written, said",
    [
        (EN, "Card ending 4821", "Card ending four eight two one"),
        (EN, "Your HDFC credit card ending in 4821", "Your HDFC credit card ending in four eight two one"),
        (EN, "last 4 digits 4821", "last four digits four eight two one"),
        (HI, "अंतिम 4 अंक 4821", "अंतिम चार अंक चार आठ दो एक"),
        (EN, "year ending 2026", "year ending two thousand and twenty six"),
    ],
)
def test_the_end_of_a_card_number_is_said_digit_by_digit(language, written, said):
    assert free(written, language) == said


def test_the_end_of_a_card_number_is_repeated_like_a_code():
    assert normalize("Card ending 4821.", EN).text.endswith("I repeat, four eight two one.")


def test_the_older_reading_does_not_change():
    assert normalize("Card ending 4821", EN, style="v1").text.endswith(
        "four thousand eight hundred and twenty one"
    )
    assert normalize("ravi92@gmail.com", EN, style="v1").text == "ravi ninety two@gmail.com"
