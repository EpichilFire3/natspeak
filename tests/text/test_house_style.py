"""The house style (style v3): how each kind of value is said, rule by rule.

The rules are the table in docs/house-style.md, in its order. Each is
quoted above its cases. A case is (language, what is written, what is said).

There are two paths, and both are checked:
- free text: the kit finds the values in a plain sentence by itself -> `free(...)`
- tagged: the application marks a value, its kind and its canonical value -> `tagged(...)`

Commas in the expected text are short pauses. In the tagged path rupees and paise are two groups, so there is
a comma between them.
"""

from __future__ import annotations

import pytest

from voice_ai.adapt.capabilities import load_capabilities
from voice_ai.adapt.models import ListenerContext
from voice_ai.adapt.policy import make_plan
from voice_ai.contracts import CriticalSpan, Utterance
from voice_ai.text.normalize import normalize
from voice_ai.text.style_v3 import Options, forms

HI, MR, GU, EN = "hi-IN", "mr-IN", "gu-IN", "en-IN"


def free(text, language, **options):
    return normalize(text, language, style="v3", **options).text


def tagged(kind, written, value, language, **options):
    said = forms(kind, value, language, written, options=Options(**options))[0].text
    return " ".join(said.split())  # the long pauses are line breaks


# ======================================================================================== AMOUNT, whole


# "Standard notation in words. Hindi, Marathi, Gujarati: always lakh and crore."
@pytest.mark.parametrize("language, written, said", [
    (HI, "₹3,45,000", "तीन लाख पैंतालीस हज़ार रुपये"),
    (HI, "₹345,000", "तीन लाख पैंतालीस हज़ार रुपये"),  # western commas change nothing
    (HI, "₹345000", "तीन लाख पैंतालीस हज़ार रुपये"),
    (HI, "₹2,00,00,000", "दो करोड़ रुपये"),
    (MR, "₹345,000", "तीन लाख पंचेचाळीस हजार रुपये"),
    (GU, "₹345,000", "ત્રણ લાખ પિસ્તાલીસ હજાર રૂપિયા"),
])  # fmt: skip
def test_amount_regional_languages_count_in_lakh(language, written, said):
    assert free(written, language) == said
    assert tagged("amount", written, written.strip("₹").replace(",", ""), language) == said


# "English: the currency symbol decides first (₹, Rs, Rs., INR, /- give lakh; $ gives million), the comma
#  placement overrides it (3,45,000 lakh, 345,000 thousand and million), and with no signal en-IN uses lakh."
@pytest.mark.parametrize("language, written, value, said", [
    (EN, "₹1250000", "1250000", "twelve lakh fifty thousand rupees"),
    (EN, "Rs 1250000", "1250000", "twelve lakh fifty thousand rupees"),
    (EN, "Rs. 1250000", "1250000", "twelve lakh fifty thousand rupees"),
    (EN, "INR 1250000", "1250000", "twelve lakh fifty thousand rupees"),
    (EN, "1250000/-", "1250000", "twelve lakh fifty thousand rupees"),
    (EN, "$1250000", "1250000", "one million two hundred and fifty thousand dollars"),
    (EN, "₹3,45,000", "345000", "three lakh forty five thousand rupees"),
    (EN, "₹345,000", "345000", "three hundred and forty five thousand rupees"),
    (EN, "₹1,250,000", "1250000", "one million two hundred and fifty thousand rupees"),
    (EN, "1250000 rupees", "1250000", "twelve lakh fifty thousand rupees"),
])  # fmt: skip
def test_amount_english_lakh_or_million(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language) == said


# The option `number_system` settles it by hand, in English.
@pytest.mark.parametrize("system, said", [
    ("lakh", "three lakh forty five thousand rupees"),
    ("million", "three hundred and forty five thousand rupees"),
])  # fmt: skip
def test_amount_number_system_option(system, said):
    assert free("₹345000", EN, number_system=system) == said
    assert tagged("amount", "₹345000", "345000", EN, number_system=system) == said


# "A magnitude written with a decimal (₹3.45 लाख, ₹1.5 lakh) is expanded."
# "Never a half or quarter word in an amount."
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "₹3.45 लाख", "345000", "तीन लाख पैंतालीस हज़ार रुपये"),
    (HI, "₹1.5 लाख", "150000", "एक लाख पचास हज़ार रुपये"),  # not डेढ़ लाख
    (HI, "₹2.5 करोड़", "25000000", "दो करोड़ पचास लाख रुपये"),  # not ढाई करोड़
    (HI, "1.5 लाख रुपये", "150000", "एक लाख पचास हज़ार रुपये"),
    (MR, "₹3.45 लाख", "345000", "तीन लाख पंचेचाळीस हजार रुपये"),
    (MR, "₹1.5 लाख", "150000", "एक लाख पन्नास हजार रुपये"),
    (GU, "₹3.45 લાખ", "345000", "ત્રણ લાખ પિસ્તાલીસ હજાર રૂપિયા"),
    (GU, "₹1.5 લાખ", "150000", "એક લાખ પચાસ હજાર રૂપિયા"),
    (EN, "₹1.5 lakh", "150000", "one lakh fifty thousand rupees"),
    (EN, "$1.5 million", "1500000", "one million five hundred thousand dollars"),
    (EN, "₹1.5 lakh crore", "1500000000000", "one lakh fifty thousand crore rupees"),
])  # fmt: skip
def test_amount_with_a_magnitude_is_expanded(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language) == said


# The same when the magnitude word carries a case ending: the ending moves to the rupee word.
@pytest.mark.parametrize("language, written, value, said", [
    (MR, "₹6.25 लाखांचे", "625000", "सहा लाख पंचवीस हजार रुपयांचे"),
    (MR, "₹6.25 लाखाचे", "625000", "सहा लाख पंचवीस हजार रुपयांचे"),
    (MR, "₹6.25 लाखांची", "625000", "सहा लाख पंचवीस हजार रुपयांची"),
    (MR, "₹6.25 लाखांचा", "625000", "सहा लाख पंचवीस हजार रुपयांचा"),
    (MR, "₹1.2 कोटींचे", "12000000", "एक कोटी वीस लाख रुपयांचे"),
    (MR, "₹1.2 कोटीचे", "12000000", "एक कोटी वीस लाख रुपयांचे"),
    (MR, "₹2 कोटींची", "20000000", "दोन कोटी रुपयांची"),
    (MR, "₹7.5 हजारांचे", "7500", "सात हजार पाचशे रुपयांचे"),
    (MR, "₹1.5 लाखांपर्यंत", "150000", "एक लाख पन्नास हजार रुपयांपर्यंत"),
    (MR, "$1.5 लाखांचे", "150000", "एक लाख पन्नास हजार डॉलरचे"),
    (HI, "₹6.25 लाख का", "625000", "छह लाख पच्चीस हज़ार रुपये का"),
    (HI, "₹6.25 लाखका", "625000", "छह लाख पच्चीस हज़ार रुपये का"),
    (HI, "₹1.2 करोड़ों का", "12000000", "एक करोड़ बीस लाख रुपयों का"),
    (GU, "₹6.25 લાખના", "625000", "છ લાખ પચ્ચીસ હજાર રૂપિયાના"),
    (GU, "₹6.25 લાખનું", "625000", "છ લાખ પચ્ચીસ હજાર રૂપિયાનું"),
    (GU, "₹1.2 કરોડની", "12000000", "એક કરોડ વીસ લાખ રૂપિયાની"),
])  # fmt: skip
def test_amount_magnitude_with_an_ending(language, written, value, said):
    assert free(written, language) == said
    number, word = written.split(" ", 1)
    # Tagged, the application may mark the figures only, or the magnitude word with them.
    start = len(number)
    for end in (start, start + 1 + len(word)):
        span = CriticalSpan(kind="amount", value=value, char_start=0, char_end=end)
        line = Utterance(id="r", language=language, text=written, spans=[span])
        voice = (load_capabilities(), "sarvam", "bulbul:v4-flash")
        assert make_plan(line, ListenerContext(), 1, *voice, style="v3").text == said


# ======================================================================================== AMOUNT, decimal


# "Unit and sub-unit from the symbol: rupee and paise, dollar and cent. Two decimals are the sub-unit as one
#  number (fifty four paise); .5 is fifty; .00 is left out."
@pytest.mark.parametrize("language, written, said", [
    (HI, "₹1,250.54", "एक हज़ार दो सौ पचास रुपये चौवन पैसे"),
    (HI, "₹12.5", "बारह रुपये पचास पैसे"),
    (HI, "₹500.00", "पाँच सौ रुपये"),
    (HI, "$1,250.54", "एक हज़ार दो सौ पचास डॉलर चौवन सेंट"),
    (MR, "₹1,250.54", "एक हजार दोनशे पन्नास रुपये चोपन्न पैसे"),
    (MR, "$12.50", "बारा डॉलर पन्नास सेंट"),
    (GU, "₹1,250.54", "એક હજાર બસો પચાસ રૂપિયા ચોપન પૈસા"),
    (GU, "$12.50", "બાર ડૉલર પચાસ સેન્ટ"),
    (EN, "₹1,250.54", "one thousand two hundred and fifty rupees and fifty four paise"),
    (EN, "$1,250.54", "one thousand two hundred and fifty dollars and fifty four cents"),
    (EN, "$1.01", "one dollar and one cent"),
    (EN, "₹12.5", "twelve rupees and fifty paise"),
    (EN, "₹0.75", "seventy five paise"),
    (EN, "₹500.00", "five hundred rupees"),
])  # fmt: skip
def test_amount_paise_and_cents(language, written, said):
    assert free(written, language) == said


@pytest.mark.parametrize("language, written, value, said", [
    (HI, "₹1,250.54", "1250.54", "एक हज़ार दो सौ पचास रुपये, चौवन पैसे"),
    (MR, "₹1,250.54", "1250.54", "एक हजार दोनशे पन्नास रुपये, चोपन्न पैसे"),
    (GU, "₹1,250.54", "1250.54", "એક હજાર બસો પચાસ રૂપિયા, ચોપન પૈસા"),
    (EN, "$1,250.54", "1250.54", "one thousand two hundred and fifty dollars, and fifty four cents"),
])  # fmt: skip
def test_amount_tagged_has_a_pause_before_the_paise(language, written, value, said):
    assert tagged("amount", written, value, language) == said


# "Three or more decimals fall back to point and digits."
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "₹96.725", "96.725", "छियानवे पॉइंट सात दो पाँच रुपये"),
    (MR, "₹96.725", "96.725", "शहाण्णव पॉइंट सात दोन पाच रुपये"),
    (GU, "₹96.725", "96.725", "છન્નું પોઇન્ટ સાત બે પાંચ રૂપિયા"),
    (EN, "$1.0845", "1.0845", "one point zero eight four five dollars"),
])  # fmt: skip
def test_amount_three_decimals_use_point(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language) == said


# ======================================================================================== DATE


# "The month is always said by name."
@pytest.mark.parametrize("language, written, said", [
    (HI, "09/01/2027", "नौ जनवरी दो हज़ार सत्ताईस"),
    (MR, "09/01/2027", "नऊ जानेवारी दोन हजार सत्तावीस"),
    (GU, "09/01/2027", "નવ જાન્યુઆરી બે હજાર સત્તાવીસ"),
    (EN, "09/01/2027", "ninth January twenty twenty seven"),
    (EN, "9 January 2027", "ninth January twenty twenty seven"),
])  # fmt: skip
def test_date_month_by_name(language, written, said):
    assert free(written, language) == said
    # Tagged: the value is already settled (2027-01-09), and day, month and year are three groups.
    assert tagged("date", written, "2027-01-09", language).replace(",", "") == said


# "Order found from the trivial to the detailed: a four-digit first field is year first (ISO too); a field
#  above 12 settles day and month; only then the default of the locale (day first in India; en-US: month
#  first), which an option `date_order` overrides."
@pytest.mark.parametrize("language, written, options, said", [
    (EN, "2027-01-09", {}, "ninth January twenty twenty seven"),  # year first
    (HI, "2027-01-09", {}, "नौ जनवरी दो हज़ार सत्ताईस"),
    (MR, "2027/01/09", {}, "नऊ जानेवारी दोन हजार सत्तावीस"),
    (GU, "2027-01-09", {}, "નવ જાન્યુઆરી બે હજાર સત્તાવીસ"),
    (EN, "2027-01-09", {"date_order": "MDY"}, "ninth January twenty twenty seven"),  # never overridden
    (EN, "01/15/2027", {}, "fifteenth January twenty twenty seven"),  # a field above 12
    (EN, "15/01/2027", {"date_order": "MDY"}, "fifteenth January twenty twenty seven"),
    (EN, "03/04/2027", {}, "third April twenty twenty seven"),  # the locale
    ("en-US", "03/04/2027", {}, "fourth March twenty twenty seven"),
    (EN, "03/04/2027", {"date_order": "MDY"}, "fourth March twenty twenty seven"),  # the option
    (HI, "03/04/2027", {"date_order": "MDY"}, "चार मार्च दो हज़ार सत्ताईस"),
    ("en-US", "03/04/2027", {"date_order": "DMY"}, "third April twenty twenty seven"),
    (EN, "27/01/09", {"date_order": "YMD"}, "ninth January twenty twenty seven"),
])  # fmt: skip
def test_date_order(language, written, options, said):
    assert free(written, language, **options) == said


# ======================================================================================== A/B


# "a/b/yyyy is a date. A bare a/b is a date only next to a date word (on, by, dated, तक, तारीख, को)."
@pytest.mark.parametrize("language, written, said", [
    (HI, "3/4 तक भरें", "तीन अप्रैल तक भरें"),
    (HI, "तारीख 3/4 है", "तारीख तीन अप्रैल है"),
    (HI, "3/4 को आएँ", "तीन अप्रैल को आएँ"),
    (MR, "3/4 पर्यंत भरा", "तीन एप्रिल पर्यंत भरा"),
    (MR, "3/4 रोजी या", "तीन एप्रिल रोजी या"),
    (GU, "3/4 સુધી ભરો", "ત્રણ એપ્રિલ સુધી ભરો"),
    (GU, "3/4ના રોજ આવો", "ત્રણ એપ્રિલના રોજ આવો"),
    (EN, "Pay by 3/4 please", "Pay by third April please"),
    (EN, "dated 3/4", "dated third April"),
])  # fmt: skip
def test_a_b_beside_a_date_word_is_a_date(language, written, said):
    assert free(written, language) == said


# "Otherwise it is said 'a by b' in the language's words. Never left as three/four."
@pytest.mark.parametrize("language, written, said", [
    (HI, "3/4 हिस्सा", "तीन बटा चार हिस्सा"),
    (HI, "फ्लैट 12/3 को", "फ्लैट बारह बटा तीन को"),  # a flat is not a date, whatever follows
    (MR, "3/4 भाग", "तीन बाय चार भाग"),
    (GU, "3/4 ભાગ", "ત્રણ બાય ચાર ભાગ"),
    (EN, "Flat 12/3", "Flat twelve by three"),
    (EN, "open 24/7", "open twenty four by seven"),
    (EN, "1/2 kg", "one by two kg"),
])  # fmt: skip
def test_a_b_otherwise_is_a_by_b(language, written, said):
    assert free(written, language) == said


# ======================================================================================== TIME


# "The numbers by default. The part of the day is always said as a word of the sentence's language and
#  Latin AM or PM is never left in an Indian-language line."
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "6:45 PM", "18:45", "शाम छह बजकर पैंतालीस मिनट"),
    (HI, "शाम 6:45 बजे", "18:45", "शाम छह बजकर पैंतालीस मिनट"),
    (HI, "18:45", "18:45", "शाम छह बजकर पैंतालीस मिनट"),
    (HI, "9 AM", "09:00", "सुबह नौ बजे"),
    (MR, "6:45 PM", "18:45", "संध्याकाळी सहा वाजून पंचेचाळीस मिनिटे"),
    (GU, "6:45 PM", "18:45", "સાંજે છ વાગીને પિસ્તાલીસ મિનિટે"),
    (EN, "6:45 PM", "18:45", "six forty five in the evening"),
    (EN, "9:05 am", "09:05", "nine oh five in the morning"),
])  # fmt: skip
def test_time_numbers_and_a_word_for_the_part_of_the_day(language, written, value, said):
    assert free(written, language) == said
    assert tagged("time", written, value, language) == said


# Marathi: "11:20 वाजता" means "at 11:20", so the minutes take the ending of "at": मिनिटांनी, not मिनिटे.
@pytest.mark.parametrize("written, said", [
    ("भेट 11:20 AM वाजता आहे", "भेट सकाळी अकरा वाजून वीस मिनिटांनी आहे"),
    ("संध्याकाळी 6:45 वाजता या", "संध्याकाळी सहा वाजून पंचेचाळीस मिनिटांनी या"),
    ("सकाळी 11:00 वाजता या", "सकाळी अकरा वाजता या"),
    ("सकाळी 10:20 वाजता नंतर", "सकाळी दहा वाजून वीस मिनिटे नंतर"),
    ("वेळ 6:45 PM", "वेळ संध्याकाळी सहा वाजून पंचेचाळीस मिनिटे"),  # no "at" in the text
])  # fmt: skip
def test_time_marathi_at(written, said):
    assert free(written, MR) == said


# "05:00 to 11:59 morning, 12:00 to 16:59 afternoon, 17:00 to 19:59 evening, 20:00 to 04:59 night."
@pytest.mark.parametrize("value, hi, mr, gu, en", [
    ("04:59", "रात", "रात्री", "રાત્રે", "at night"),
    ("05:00", "सुबह", "सकाळी", "સવારે", "in the morning"),
    ("11:59", "सुबह", "सकाळी", "સવારે", "in the morning"),
    ("12:00", "दोपहर", "दुपारी", "બપોરે", "in the afternoon"),
    ("16:59", "दोपहर", "दुपारी", "બપોરે", "in the afternoon"),
    ("17:00", "शाम", "संध्याकाळी", "સાંજે", "in the evening"),
    ("19:59", "शाम", "संध्याकाळी", "સાંજે", "in the evening"),
    ("20:00", "रात", "रात्री", "રાત્રે", "at night"),
    ("00:30", "रात", "रात्री", "રાત્રે", "at night"),
])  # fmt: skip
def test_time_parts_of_the_day(value, hi, mr, gu, en):
    assert tagged("time", value, value, HI).startswith(hi + " ")
    assert tagged("time", value, value, MR).startswith(mr + " ")
    assert tagged("time", value, value, GU).startswith(gu + " ")
    assert tagged("time", value, value, EN).endswith(" " + en)


# "Option clock='colloquial' gives quarter-past, half-past and quarter-to in all four languages."
@pytest.mark.parametrize("language, quarter_past, half_past, quarter_to", [
    (HI, "शाम सवा छह बजे", "शाम साढ़े छह बजे", "शाम पौने सात बजे"),
    (MR, "संध्याकाळी सव्वा सहा वाजता", "संध्याकाळी साडेसहा वाजता", "संध्याकाळी पावणे सात वाजता"),
    (GU, "સાંજે સવા છ વાગ્યે", "સાંજે સાડા છ વાગ્યે", "સાંજે પોણા સાત વાગ્યે"),
    (EN, "quarter past six in the evening", "half past six in the evening",
     "quarter to seven in the evening"),
])  # fmt: skip
def test_time_colloquial_option(language, quarter_past, half_past, quarter_to):
    for written, value, said in (("6:15 PM", "18:15", quarter_past), ("6:30 PM", "18:30", half_past),
                                 ("6:45 PM", "18:45", quarter_to)):  # fmt: skip
        assert free(written, language, clock="colloquial") == said
        assert tagged("time", written, value, language, clock="colloquial") == said


# Not in the spec: with no AM, PM or part of the day beside it, 6:45 could be either, so nothing is added.
@pytest.mark.parametrize("language, written, said", [
    (HI, "6:45 बजे", "छह बजकर पैंतालीस मिनट"),
    (EN, "at 6:45", "at six forty five"),
])  # fmt: skip
def test_time_an_unknown_half_of_the_day_is_not_made_up(language, written, said):
    assert free(written, language) == said


# Not in the spec: an ending written on बजे, वाजता, रुपये or लाख stays, and what it says is not said twice.
@pytest.mark.parametrize("language, written, said", [
    (MR, "संध्याकाळी 5:30 वाजेपर्यंत", "संध्याकाळी पाच तीस वाजेपर्यंत"),
    (GU, "સાંજે 5:30 વાગ્યાથી", "સાંજે પાંચ ત્રીસ વાગ્યાથી"),
    (HI, "500 रुपयों का", "पाँच सौ रुपयों का"),
    (MR, "500 रुपयांची", "पाचशे रुपयांची"),
    (GU, "₹3.45 લાખનો", "ત્રણ લાખ પિસ્તાલીસ હજાર રૂપિયાનો"),
])  # fmt: skip
def test_words_with_an_ending_of_their_own(language, written, said):
    assert free(written, language) == said


# ======================================================================================== PHONE


# "One digit at a time, grouped as written; spaces and hyphens are pauses. No gaps written: 5 and 5 for a
#  ten-digit mobile, a country code apart, 4-3-3 for a 1800 number. Zero is शून्य. Never 'double'."
@pytest.mark.parametrize("language, written, said", [
    (HI, "98765 43210", "नौ आठ सात छह पाँच, चार तीन दो एक शून्य"),
    (HI, "987-654-3210", "नौ आठ सात, छह पाँच चार, तीन दो एक शून्य"),  # hyphens are pauses here
    (HI, "9876543210", "नौ आठ सात छह पाँच, चार तीन दो एक शून्य"),
    (HI, "+919876543210", "प्लस नौ एक, नौ आठ सात छह पाँच, चार तीन दो एक शून्य"),
    (MR, "9876543210", "नऊ आठ सात सहा पाच, चार तीन दोन एक शून्य"),
    (MR, "022 4100 8800", "शून्य दोन दोन, चार एक शून्य शून्य, आठ आठ शून्य शून्य"),
    (GU, "9876543210", "નવ આઠ સાત છ પાંચ, ચાર ત્રણ બે એક શૂન્ય"),
    (GU, "1800 102 030", "એક આઠ શૂન્ય શૂન્ય, એક શૂન્ય બે, શૂન્ય ત્રણ શૂન્ય"),
    (EN, "1800102030", "one eight zero zero, one zero two, zero three zero"),
    (EN, "+91 98765 43210", "plus nine one, nine eight seven six five, four three two one zero"),
    (EN, "98440 01177", "nine eight four four zero, zero one one seven seven"),
])  # fmt: skip
def test_phone_groups(language, written, said):
    value = "".join(c for c in written if c.isdigit())
    assert free(written, language, repeat=False) == said
    assert tagged("phone", written, value, language) == said


# ======================================================================================== CODE


# "One character at a time; letters are never read as a word (REF is R, E, F). A hyphen is spoken, as 'dash'
#  (डैश, डॅश, ડેશ); a slash, dot and underscore are spoken too; a space is a pause."
@pytest.mark.parametrize("language, written, said", [
    (HI, "REF66129", "R E F, छह छह एक, दो नौ"),
    (HI, "KE-2F2L-0077", "K E डैश, दो F दो L डैश, शून्य शून्य सात सात"),
    (HI, "MH 07 QZ 3151", "M H, शून्य सात, Q Z, तीन एक पाँच एक"),
    (HI, "INV/27/A_B.12", "I N V स्लैश, दो सात स्लैश, A अंडरस्कोर, B डॉट, एक दो"),
    (MR, "KE-2F2L-0077", "K E डॅश, दोन F दोन L डॅश, शून्य शून्य सात सात"),
    (MR, "INV/27/A_B.12", "I N V स्लॅश, दोन सात स्लॅश, A अंडरस्कोर, B डॉट, एक दोन"),
    (GU, "KE-2F2L-0077", "K E ડેશ, બે F બે L ડેશ, શૂન્ય શૂન્ય સાત સાત"),
    (GU, "INV/27/A_B.12", "I N V સ્લેશ, બે સાત સ્લેશ, A અંડરસ્કોર, B ડૉટ, એક બે"),
    (EN, "REF66129", "R E F, six six one, two nine"),
    (EN, "KE-2F2L-0077", "K E dash, two F two L dash, zero zero seven seven"),
    (EN, "INV/27/A_B.12", "I N V slash, two seven slash, A underscore, B dot, one two"),
])  # fmt: skip
def test_code_characters_and_separators(language, written, said):
    value = "".join(c for c in written if c.isalnum())
    assert free(written, language, repeat=False) == said
    assert tagged("code", written, value, language) == said


# A code of digits only is found in free text by the word before it.
@pytest.mark.parametrize("language, written, said", [
    (HI, "ओटीपी 4554", "ओटीपी चार पाँच पाँच चार"),
    (MR, "पिन कोड 413311", "पिन कोड चार एक तीन, तीन एक एक"),
    (GU, "કોડ 4554", "કોડ ચાર પાંચ પાંચ ચાર"),
    (EN, "OTP is 427913", "OTP is four two seven, nine one three"),
])  # fmt: skip
def test_code_of_digits_after_its_word(language, written, said):
    assert free(written, language, repeat=False) == said


# ======================================================================================== REPEAT


# "On by default for every phone and code. The value is said again after the end of the sentence that holds
#  it, behind a short lead-in: 'I repeat', 'फिर से', 'पुन्हा एकदा', 'ફરીથી'. Never in the middle of a sentence."
REPEATS = [
    (HI, "कोड 4554 बताएँ। धन्यवाद।", ("code", "4554"),
     "कोड चार पाँच पाँच चार बताएँ। फिर से, चार पाँच पाँच चार। धन्यवाद।"),
    (MR, "कोड 4554 सांगा. धन्यवाद.", ("code", "4554"),
     "कोड चार पाच पाच चार सांगा. पुन्हा एकदा, चार पाच पाच चार. धन्यवाद."),
    (GU, "કોડ 4554 બતાવો. આભાર.", ("code", "4554"),
     "કોડ ચાર પાંચ પાંચ ચાર બતાવો. ફરીથી, ચાર પાંચ પાંચ ચાર. આભાર."),
    (EN, "Call 98765 43210 before noon. Thank you.", ("phone", "98765 43210"),
     "Call nine eight seven six five, four three two one zero before noon. "
     "I repeat, nine eight seven six five, four three two one zero. Thank you."),
    # no full stop at the end: one is added first
    (EN, "Your PIN is 4554", ("code", "4554"),
     "Your PIN is four five five four. I repeat, four five five four."),
    # the dot of "Dr." does not end the sentence
    (EN, "Give code 4554 to Dr. Rao today. Thanks.", ("code", "4554"),
     "Give code four five five four to Doctor Rao today. I repeat, four five five four. Thanks."),
]  # fmt: skip


@pytest.mark.parametrize("language, text, mark, said", REPEATS)
def test_repeat_after_the_sentence_free_text(language, text, mark, said):
    assert free(text, language) == said


@pytest.mark.parametrize("language, text, mark, said", REPEATS)
def test_repeat_after_the_sentence_tagged(language, text, mark, said):
    kind, written = mark
    start = text.index(written)
    span = CriticalSpan(kind=kind, value=written.replace(" ", ""), char_start=start,
                        char_end=start + len(written))  # fmt: skip
    line = Utterance(id="r", language=language, text=text, spans=[span])
    plan = make_plan(line, ListenerContext(), 1, load_capabilities(), "sarvam", "bulbul:v4-flash", style="v3")
    # This path also puts pauses around the value, and leaves words outside the marked value alone.
    without_pauses = " ".join(plan.text.replace(",", " ").split())
    assert without_pauses == " ".join(said.replace(",", " ").replace("Doctor", "Dr.").split())


# "Option repeat=False turns it off."
@pytest.mark.parametrize("language, written, said", [
    (HI, "कोड 4554 बताएँ।", "कोड चार पाँच पाँच चार बताएँ।"),
    (MR, "कोड 4554 सांगा.", "कोड चार पाच पाच चार सांगा."),
    (GU, "કોડ 4554 બતાવો.", "કોડ ચાર પાંચ પાંચ ચાર બતાવો."),
    (EN, "Your PIN is 4554.", "Your PIN is four five five four."),
])  # fmt: skip
def test_repeat_off(language, written, said):
    assert free(written, language, repeat=False) == said


# ======================================================================================== QUANTITY, whole


# "Half and quarter words are used with hundred, thousand, lakh and crore in Hindi, Marathi and Gujarati,
#  whether written 1.5 लाख or 1,50,000. Other magnitudes with a decimal are expanded in those languages."
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "1.5 लाख", "150000", "डेढ़ लाख"),
    (HI, "1,50,000", "150000", "डेढ़ लाख"),
    (HI, "1,25,000", "125000", "सवा लाख"),
    (HI, "2500", "2500", "ढाई हज़ार"),
    (HI, "3.5 करोड़", "35000000", "साढ़े तीन करोड़"),
    (HI, "150", "150", "डेढ़ सौ"),
    (HI, "175", "175", "पौने दो सौ"),
    (HI, "975", "975", "नौ सौ पचहत्तर"),  # not "quarter to ten hundred"
    (HI, "3.45 लाख", "345000", "तीन लाख पैंतालीस हज़ार"),
    (HI, "345,000", "345000", "तीन लाख पैंतालीस हज़ार"),
    (MR, "1.5 लाख", "150000", "दीड लाख"),
    (MR, "2,500", "2500", "अडीच हजार"),
    (MR, "150", "150", "दीडशे"),
    (MR, "250", "250", "अडीचशे"),
    (MR, "350", "350", "साडेतीनशे"),
    (MR, "3.45 लाख", "345000", "तीन लाख पंचेचाळीस हजार"),
    (GU, "1.5 લાખ", "150000", "દોઢ લાખ"),
    (GU, "2,500", "2500", "અઢી હજાર"),
    (GU, "150", "150", "દોઢસો"),
    (GU, "350", "350", "સાડા ત્રણસો"),
    (GU, "3.45 લાખ", "345000", "ત્રણ લાખ પિસ્તાલીસ હજાર"),
])  # fmt: skip
def test_quantity_half_words_with_a_magnitude(language, written, value, said):
    assert free(written, language) == said
    assert tagged("quantity", written, value, language) == said


# The same with a case ending on the magnitude word.
@pytest.mark.parametrize("language, written, said", [
    (MR, "6.25 लाखांचे", "सव्वा सहा लाखांचे"),
    (MR, "1.5 लाखाचे", "दीड लाखाचे"),
    (MR, "3.45 लाखांचे", "तीन लाख पंचेचाळीस हजारांचे"),
    (MR, "1.2 कोटींचे", "एक कोटी वीस लाखांचे"),
    (MR, "2.5 कोटीचे", "अडीच कोटीचे"),
    (MR, "5 लाखांचे", "पाच लाखांचे"),
    (HI, "6.25 लाख का", "सवा छह लाख का"),
    (HI, "3.45 करोड़ों", "तीन करोड़ पैंतालीस लाख"),
    (GU, "6.25 લાખનું", "સવા છ લાખનું"),
    (GU, "3.45 કરોડની", "ત્રણ કરોડ પિસ્તાલીસ લાખની"),
])  # fmt: skip
def test_quantity_magnitude_with_an_ending(language, written, said):
    assert free(written, language) == said


# The rule as given: always डेढ़ लाख गाड़ी, but एक लाख पचास हज़ार रुपये.
def test_a_quantity_is_not_an_amount():
    assert free("1.5 लाख गाड़ियाँ, ₹1.5 लाख", HI) == "डेढ़ लाख गाड़ियाँ, एक लाख पचास हज़ार रुपये"
    assert free("1.5 लाख गाड्या, ₹1.5 लाख", MR) == "दीड लाख गाड्या, एक लाख पन्नास हजार रुपये"
    assert free("1.5 લાખ ગાડી, ₹1.5 લાખ", GU) == "દોઢ લાખ ગાડી, એક લાખ પચાસ હજાર રૂપિયા"
    assert free("1.5 lakh cars, ₹1.5 lakh", EN) == "one point five lakh cars, one lakh fifty thousand rupees"


# "English keeps a written 3.45 lakh as 'three point four five lakh'. Number system as for amounts, with no
#  currency signal."
@pytest.mark.parametrize("language, written, value, said", [
    (EN, "3.45 lakh", "345000", "three point four five lakh"),
    (EN, "1.5 million", "1500000", "one point five million"),
    (EN, "3,45,000", "345000", "three lakh forty five thousand"),
    (EN, "345,000", "345000", "three hundred and forty five thousand"),
    (EN, "1,250,000", "1250000", "one million two hundred and fifty thousand"),
    (EN, "345000", "345000", "three lakh forty five thousand"),
])  # fmt: skip
def test_quantity_english(language, written, value, said):
    assert free(written, language) == said
    assert tagged("quantity", written, value, language) == said


# ======================================================================================== QUANTITY, decimal


# "A half or quarter word where one exists and the whole part is under 100."
@pytest.mark.parametrize("language, half, one_and_half, two_and_half, n_and_half, quarter, less_quarter", [
    (HI, "आधा", "डेढ़", "ढाई", "साढ़े सात", "सवा सात", "पौने आठ"),
    (MR, "अर्धा", "दीड", "अडीच", "साडेसात", "सव्वा सात", "पावणे आठ"),
    (GU, "અડધો", "દોઢ", "અઢી", "સાડા સાત", "સવા સાત", "પોણા આઠ"),
])  # fmt: skip
def test_quantity_half_and_quarter_words(
    language, half, one_and_half, two_and_half, n_and_half, quarter, less_quarter
):
    for written, said in (("0.5", half), ("1.5", one_and_half), ("2.5", two_and_half), ("7.5", n_and_half),
                          ("7.25", quarter), ("7.75", less_quarter)):  # fmt: skip
        assert free(written, language) == said
        assert tagged("quantity", written, written, language) == said


@pytest.mark.parametrize("language, quarter, three_quarters", [
    (HI, "पाव", "पौन"), (MR, "पाव", "पाऊण"), (GU, "પા", "પોણો"),
])  # fmt: skip
def test_quantity_quarters_alone(language, quarter, three_quarters):
    assert free("0.25", language) == quarter
    assert free("0.75", language) == three_quarters


# "Every other decimal: 'point' in all four languages (पॉइंट, પોઇન્ટ), then the digits one at a time. English
#  always says 'point'."
@pytest.mark.parametrize("language, written, said", [
    (HI, "7.54", "सात पॉइंट पाँच चार"),
    (HI, "120.5", "एक सौ बीस पॉइंट पाँच"),  # 100 and over: no half word
    (MR, "7.54", "सात पॉइंट पाच चार"),
    (GU, "7.54", "સાત પોઇન્ટ પાંચ ચાર"),
    (EN, "7.54", "seven point five four"),
    (EN, "7.5", "seven point five"),
    (EN, "2.25", "two point two five"),
])  # fmt: skip
def test_quantity_point(language, written, said):
    assert free(written, language) == said
    assert tagged("quantity", written, written, language) == said


@pytest.mark.parametrize("language, written, said", [
    (HI, "7.5%", "साढ़े सात प्रतिशत"), (MR, "7.6%", "सात पॉइंट सहा टक्के"), (GU, "7.6%", "સાત પોઇન્ટ છ ટકા"),
    (EN, "7.5%", "seven point five percent"),
])  # fmt: skip
def test_quantity_percent(language, written, said):
    assert free(written, language) == said
    assert tagged("quantity", written, written.strip("%"), language) == said


# ======================================================================================== the seven faults


# What the free-text path got wrong on 27 Dec, and says now.
@pytest.mark.parametrize("language, written, said", [
    (EN, "345,000", "three hundred and forty five thousand"),
    (EN, "1,250,000", "one million two hundred and fifty thousand"),
    (EN, "$1,250.54", "one thousand two hundred and fifty dollars and fifty four cents"),
    (EN, "2027-01-09", "ninth January twenty twenty seven"),
    (HI, "₹3.45 लाख", "तीन लाख पैंतालीस हज़ार रुपये"),
    (HI, "REF66129 लाएँ।", "R E F, छह छह एक, दो नौ लाएँ। फिर से, R E F, छह छह एक, दो नौ।"),
    (HI, "6:45 PM पर", "शाम छह बजकर पैंतालीस मिनट पर"),
    (GU, "6:45 PM પહેલાં", "સાંજે છ વાગીને પિસ્તાલીસ મિનિટે પહેલાં"),
    (EN, "3/4 of it", "three by four of it"),
])  # fmt: skip
def test_the_faults_found_on_27_december(language, written, said):
    assert free(written, language) == said


def test_style_v1_is_still_the_default_of_normalize():
    assert normalize("345,000", EN).text == "three lakh forty five thousand"
    assert normalize("6:45 PM", HI).text == "छह बजकर पैंतालीस मिनट PM"


@pytest.mark.parametrize("bad", [{"clock": "quarters"}, {"date_order": "DYM"}, {"number_system": "indian"}])
def test_an_unknown_option_is_refused(bad):
    with pytest.raises(ValueError):
        free("9:30", EN, **bad)
