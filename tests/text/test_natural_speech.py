"""Natural speech (style v3): how each kind of value is said, rule by rule.

The rules are those settled on 27 December in docs/natural-speech.md, in its order, with the answers of
28 December. Each is quoted above its cases. A case is (language, what is written, what is said).

Style v3 is what the kit does when no style is named, so no call here names one.

There are two paths, and both are checked:
- free text: the kit finds the values in a plain sentence by itself -> `free(...)`
- tagged: the application marks a value, its kind and its canonical value -> `tagged(...)`

Commas in the expected text are short pauses. In the tagged path rupees and paise are two groups, so there is
a comma between them.
"""

from __future__ import annotations

import re

import pytest

from natspeak.adapt.capabilities import load_capabilities
from natspeak.adapt.models import ListenerContext
from natspeak.adapt.policy import make_plan
from natspeak.contracts import CriticalSpan, Utterance
from natspeak.text.entities import find_entities
from natspeak.text.normalize import normalize
from natspeak.text.style_v3 import Options, forms

HI, MR, GU, EN = "hi-IN", "mr-IN", "gu-IN", "en-IN"


def free(text, language, **options):
    return normalize(text, language, **options).text


def tagged(kind, written, value, language, **options):
    said = forms(kind, value, language, written, options=Options(**options))[0].text
    return " ".join(said.split())  # the long pauses are line breaks


def tagged_line(text, language, kind, written, value, form=0):
    """The whole line, with `written` marked in it: `form` 1 and up are what is said after a miss."""
    start = text.index(written)
    span = CriticalSpan(kind=kind, value=value, char_start=start, char_end=start + len(written))
    line = Utterance(id="r", language=language, text=text, spans=[span])
    voice = (load_capabilities(), "sarvam", "bulbul:v4-flash")
    return " ".join(make_plan(line, ListenerContext(), 1, *voice, forms={0: form}).text.split())


# ======================================================================================== AMOUNT, whole


# "Standard notation in words. Hindi, Marathi, Gujarati: always lakh and crore." The exception, an amount with
# a half or quarter word ("डेढ़ हज़ार"), has its own section below.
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
    (EN, "₹1260000", "1260000", "twelve lakh sixty thousand rupees"),
    (EN, "Rs 1260000", "1260000", "twelve lakh sixty thousand rupees"),
    (EN, "Rs. 1260000", "1260000", "twelve lakh sixty thousand rupees"),
    (EN, "INR 1260000", "1260000", "twelve lakh sixty thousand rupees"),
    (EN, "1260000/-", "1260000", "twelve lakh sixty thousand rupees"),
    (EN, "$1260000", "1260000", "one million two hundred and sixty thousand dollars"),
    (EN, "₹3,45,000", "345000", "three lakh forty five thousand rupees"),
    (EN, "₹345,000", "345000", "three hundred and forty five thousand rupees"),
    (EN, "₹1,260,000", "1260000", "one million two hundred and sixty thousand rupees"),
    (EN, "1260000 rupees", "1260000", "twelve lakh sixty thousand rupees"),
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


# "A magnitude written with a decimal (₹3.45 लाख) is expanded."
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "₹3.45 लाख", "345000", "तीन लाख पैंतालीस हज़ार रुपये"),
    (HI, "₹1.2 करोड़", "12000000", "एक करोड़ बीस लाख रुपये"),
    (MR, "₹3.45 लाख", "345000", "तीन लाख पंचेचाळीस हजार रुपये"),
    (GU, "₹3.45 લાખ", "345000", "ત્રણ લાખ પિસ્તાલીસ હજાર રૂપિયા"),
    (EN, "₹3.45 lakh", "345000", "three lakh forty five thousand rupees"),
    (EN, "$1.2 million", "1200000", "one million two hundred thousand dollars"),
    (EN, "₹1.2 lakh crore", "1200000000000", "one lakh twenty thousand crore rupees"),
    (HI, "₹1.2 लाख करोड़", "1200000000000", "एक लाख बीस हज़ार करोड़ रुपये"),
])  # fmt: skip
def test_amount_with_a_magnitude_is_expanded(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language) == said


# 28 Dec, 22:00: "all amounts use 'half words', above and below 1L". The same words as for a quantity, from a
# hundred up, however the amount is written. In English half and quarter hundreds and quarter thousands stay
# plain, as they do for a quantity. This replaces "never a half or quarter word in an amount" (27 Dec) and
# "only from a lakh up" (28 Dec, 19:00).
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "₹150", "150", "डेढ़ सौ रुपये"),
    (HI, "₹250", "250", "ढाई सौ रुपये"),
    (HI, "₹175", "175", "पौने दो सौ रुपये"),
    (HI, "₹1,250", "1250", "सवा हज़ार रुपये"),
    (HI, "₹1,500", "1500", "डेढ़ हज़ार रुपये"),
    (HI, "₹2,500", "2500", "ढाई हज़ार रुपये"),
    (HI, "₹7,500", "7500", "साढ़े सात हज़ार रुपये"),
    (HI, "₹1,500.00", "1500.00", "डेढ़ हज़ार रुपये"),
    (MR, "₹150", "150", "दीडशे रुपये"),
    (MR, "₹1,500", "1500", "दीड हजार रुपये"),
    (MR, "₹2,500", "2500", "अडीच हजार रुपये"),
    (MR, "₹7,500", "7500", "साडेसात हजार रुपये"),
    (GU, "₹150", "150", "દોઢસો રૂપિયા"),
    (GU, "₹1,500", "1500", "દોઢ હજાર રૂપિયા"),
    (GU, "₹2,500", "2500", "અઢી હજાર રૂપિયા"),
    (GU, "₹7,500", "7500", "સાડા સાત હજાર રૂપિયા"),
    (EN, "₹1,500", "1500", "one and a half thousand rupees"),
    (EN, "₹7,500", "7500", "seven and a half thousand rupees"),
    (EN, "$2,500", "2500", "two and a half thousand dollars"),
    (HI, "₹1.5 लाख", "150000", "डेढ़ लाख रुपये"),
    (HI, "₹1,50,000", "150000", "डेढ़ लाख रुपये"),
    (HI, "1.5 लाख रुपये", "150000", "डेढ़ लाख रुपये"),
    (HI, "₹1.25 लाख", "125000", "सवा लाख रुपये"),
    (HI, "₹6.25 लाख", "625000", "सवा छह लाख रुपये"),
    (HI, "₹4.75 लाख", "475000", "पौने पाँच लाख रुपये"),
    (HI, "₹2.5 करोड़", "25000000", "ढाई करोड़ रुपये"),
    (HI, "₹3.5 करोड़", "35000000", "साढ़े तीन करोड़ रुपये"),
    (MR, "₹1.5 लाख", "150000", "दीड लाख रुपये"),
    (MR, "₹6.25 लाख", "625000", "सव्वा सहा लाख रुपये"),
    (MR, "₹4.75 लाख", "475000", "पावणे पाच लाख रुपये"),
    (MR, "₹2.5 कोटी", "25000000", "अडीच कोटी रुपये"),
    (MR, "₹3.5 कोटी", "35000000", "साडेतीन कोटी रुपये"),
    (GU, "₹1.5 લાખ", "150000", "દોઢ લાખ રૂપિયા"),
    (GU, "₹6.25 લાખ", "625000", "સવા છ લાખ રૂપિયા"),
    (GU, "₹4.75 લાખ", "475000", "પોણા પાંચ લાખ રૂપિયા"),
    (GU, "₹2.5 કરોડ", "25000000", "અઢી કરોડ રૂપિયા"),
    (GU, "₹3.5 કરોડ", "35000000", "સાડા ત્રણ કરોડ રૂપિયા"),
    (EN, "₹1.5 lakh", "150000", "one and a half lakh rupees"),
    (EN, "₹1,50,000", "150000", "one and a half lakh rupees"),
    (EN, "₹6.25 lakh", "625000", "six and a quarter lakh rupees"),
    (EN, "₹4.75 lakh", "475000", "four and three quarter lakh rupees"),
    (EN, "₹2.5 crore", "25000000", "two and a half crore rupees"),
    (EN, "$1.5 million", "1500000", "one and a half million dollars"),
    (EN, "$1,250,000", "1250000", "one and a quarter million dollars"),
    (EN, "$2.5 billion", "2500000000", "two and a half billion dollars"),
    # added on 29 Dec: a trillion, which the other languages count as a lakh crore, like a million as ten lakh
    (EN, "$1.5 trillion", "1500000000000", "one and a half trillion dollars"),
    (EN, "$2 trillion", "2000000000000", "two trillion dollars"),
    (EN, "$1.2 trillion", "1200000000000", "one trillion two hundred billion dollars"),
    (EN, "1.5 trillion dollars", "1500000000000", "one and a half trillion dollars"),
    (HI, "$1.5 ट्रिलियन", "1500000000000", "डेढ़ लाख करोड़ डॉलर"),
    (HI, "$1.5 trillion", "1500000000000", "डेढ़ लाख करोड़ डॉलर"),
    (MR, "$1.5 ट्रिलियन", "1500000000000", "दीड लाख कोटी डॉलर"),
    (GU, "$1.5 ટ્રિલિયન", "1500000000000", "દોઢ લાખ કરોડ ડૉલર"),
    (HI, "$1.5 बिलियन", "1500000000", "डेढ़ सौ करोड़ डॉलर"),
    (HI, "$1.5 मिलियन", "1500000", "पंद्रह लाख डॉलर"),
])  # fmt: skip
def test_amount_half_words(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language) == said


# 28 Dec, 22:00: "doesn't 'dedh lakh crore' fix 1.5 lakh crore?" It does: a count of crores takes the
# same words.
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "₹1.5 लाख करोड़", "1500000000000", "डेढ़ लाख करोड़ रुपये"),
    (HI, "₹2.5 लाख करोड़", "2500000000000", "ढाई लाख करोड़ रुपये"),
    (HI, "₹3.5 लाख करोड़", "3500000000000", "साढ़े तीन लाख करोड़ रुपये"),
    (HI, "₹3.25 लाख करोड़", "3250000000000", "सवा तीन लाख करोड़ रुपये"),
    (HI, "₹4.75 लाख करोड़", "4750000000000", "पौने पाँच लाख करोड़ रुपये"),
    (MR, "₹1.5 लाख कोटी", "1500000000000", "दीड लाख कोटी रुपये"),
    (MR, "₹2.5 लाख कोटींचे", "2500000000000", "अडीच लाख कोटी रुपयांचे"),
    (GU, "₹1.5 લાખ કરોડ", "1500000000000", "દોઢ લાખ કરોડ રૂપિયા"),
    (GU, "₹4.75 લાખ કરોડ", "4750000000000", "પોણા પાંચ લાખ કરોડ રૂપિયા"),
    (EN, "₹1.5 lakh crore", "1500000000000", "one and a half lakh crore rupees"),
    (EN, "₹2.5 lakh crore", "2500000000000", "two and a half lakh crore rupees"),
    (EN, "₹4.75 lakh crore", "4750000000000", "four and three quarter lakh crore rupees"),
    (HI, "₹2,500 करोड़", "25000000000", "ढाई हज़ार करोड़ रुपये"),
    (HI, "₹150 करोड़", "1500000000", "डेढ़ सौ करोड़ रुपये"),
    (EN, "₹2,500 crore", "25000000000", "two and a half thousand crore rupees"),
    (EN, "₹150 crore", "1500000000", "one hundred and fifty crore rupees"),
])  # fmt: skip
def test_amount_half_words_with_a_count_of_crores(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language) == said


# Everything else stays in standard notation: something left over, or paise.
@pytest.mark.parametrize("language, written, value, said", [
    (HI, "₹1,600", "1600", "एक हज़ार छह सौ रुपये"),
    (HI, "₹1,550", "1550", "एक हज़ार पाँच सौ पचास रुपये"),
    (HI, "₹975", "975", "नौ सौ पचहत्तर रुपये"),
    (HI, "₹1,500.50", "1500.50", "एक हज़ार पाँच सौ रुपये पचास पैसे"),
    (HI, "₹1,50,500", "150500", "एक लाख पचास हज़ार पाँच सौ रुपये"),
    (HI, "₹1,50,000.50", "150000.50", "एक लाख पचास हज़ार रुपये पचास पैसे"),
    (HI, "₹12.50", "12.50", "बारह रुपये पचास पैसे"),
    (MR, "₹2,600", "2600", "दोन हजार सहाशे रुपये"),
    (GU, "₹2,600", "2600", "બે હજાર છસો રૂપિયા"),
    (EN, "₹150", "150", "one hundred and fifty rupees"),  # nobody says "one and a half hundred"
    (EN, "₹1,250", "1250", "one thousand two hundred and fifty rupees"),
    (EN, "₹1,50,500", "150500", "one lakh fifty thousand five hundred rupees"),
])  # fmt: skip
def test_amount_otherwise_has_no_half_words(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language).replace(",", "") == said


# The same when the magnitude word carries a case ending: the ending moves to the rupee word.
@pytest.mark.parametrize("language, written, value, said", [
    (MR, "₹6.25 लाखांचे", "625000", "सव्वा सहा लाख रुपयांचे"),
    (MR, "₹6.25 लाखाचे", "625000", "सव्वा सहा लाख रुपयांचे"),
    (MR, "₹6.25 लाखांची", "625000", "सव्वा सहा लाख रुपयांची"),
    (MR, "₹6.25 लाखांचा", "625000", "सव्वा सहा लाख रुपयांचा"),
    (MR, "₹6.35 लाखांचे", "635000", "सहा लाख पस्तीस हजार रुपयांचे"),
    (MR, "₹1.2 कोटींचे", "12000000", "एक कोटी वीस लाख रुपयांचे"),
    (MR, "₹1.2 कोटीचे", "12000000", "एक कोटी वीस लाख रुपयांचे"),
    (MR, "₹2.5 कोटींची", "25000000", "अडीच कोटी रुपयांची"),
    (MR, "₹2 कोटींची", "20000000", "दोन कोटी रुपयांची"),
    (MR, "₹7.5 हजारांचे", "7500", "साडेसात हजार रुपयांचे"),
    (MR, "₹1.5 लाखांपर्यंत", "150000", "दीड लाख रुपयांपर्यंत"),
    (MR, "₹1.5 लाखाला", "150000", "दीड लाख रुपयांना"),
    (MR, "₹1.5 लाखला", "150000", "दीड लाख रुपयांना"),
    (MR, "₹1.5 लाखांनी", "150000", "दीड लाख रुपयांनी"),
    (MR, "$1.5 लाखांचे", "150000", "दीड लाख डॉलरचे"),
    (HI, "₹6.25 लाख का", "625000", "सवा छह लाख रुपये का"),
    (HI, "₹6.25 लाखका", "625000", "सवा छह लाख रुपये का"),
    (HI, "₹1.2 करोड़ों का", "12000000", "एक करोड़ बीस लाख रुपयों का"),
    (GU, "₹6.25 લાખના", "625000", "સવા છ લાખ રૂપિયાના"),
    (GU, "₹6.25 લાખનું", "625000", "સવા છ લાખ રૂપિયાનું"),
    (GU, "₹1.2 કરોડની", "12000000", "એક કરોડ વીસ લાખ રૂપિયાની"),
])  # fmt: skip
def test_amount_magnitude_with_an_ending(language, written, value, said):
    assert free(written, language) == said
    number, word = written.split(" ", 1)
    # Tagged, the application may mark the figures only, or the magnitude word with them.
    start = len(number)
    for end in (start, start + 1 + len(word)):
        assert tagged_line(written, language, "amount", written[:end], value) == said


# 28 Dec, not in the table: an ending written on the figures goes on the rupee word, which bends for it.
# Marathi ₹500ला is "पाचशे रुपयांना" (it was "रुपयेला"). One rupee keeps the singular ending.
@pytest.mark.parametrize("language, written, value, said", [
    (MR, "₹500चे", "500", "पाचशे रुपयांचे"),
    (MR, "₹500ची", "500", "पाचशे रुपयांची"),
    (MR, "₹500चा", "500", "पाचशे रुपयांचा"),
    (MR, "₹500च्या", "500", "पाचशे रुपयांच्या"),
    (MR, "₹500ला", "500", "पाचशे रुपयांना"),
    (MR, "₹500 ला", "500", "पाचशे रुपयांना"),
    (MR, "₹500ने", "500", "पाचशे रुपयांनी"),
    (MR, "₹500त", "500", "पाचशे रुपयांत"),
    (MR, "₹500साठी", "500", "पाचशे रुपयांसाठी"),
    (MR, "₹500 साठी", "500", "पाचशे रुपयांसाठी"),
    (MR, "₹500पर्यंत", "500", "पाचशे रुपयांपर्यंत"),
    (MR, "₹500पेक्षा", "500", "पाचशे रुपयांपेक्षा"),
    (MR, "₹500च", "500", "पाचशे रुपयेच"),  # "only": the word does not bend
    (MR, "₹1ला", "1", "एक रुपयाला"),
    (MR, "₹1ने", "1", "एक रुपयाने"),
    (MR, "$500ला", "500", "पाचशे डॉलरला"),
    (HI, "₹500का", "500", "पाँच सौ रुपये का"),  # Hindi writes it as its own word
    (HI, "₹500 को", "500", "पाँच सौ रुपये को"),
    (HI, "₹500 में", "500", "पाँच सौ रुपये में"),
    (HI, "₹1 की", "1", "एक रुपये की"),  # not "एक रुपया की"
    (HI, "₹1", "1", "एक रुपया"),
    (GU, "₹500ના", "500", "પાંચસો રૂપિયાના"),
    (GU, "₹500ની", "500", "પાંચસો રૂપિયાની"),
    (GU, "₹1નો", "1", "એક રૂપિયાનો"),  # not "એક રૂપિયોનો"
    (GU, "₹1", "1", "એક રૂપિયો"),
])  # fmt: skip
def test_amount_with_an_ending_on_the_figures(language, written, value, said):
    figures = re.match(r"[₹$][\d.]+", written)[0]
    assert free(f"{written} x", language) == f"{said} x"
    assert tagged_line(f"{written} x", language, "amount", figures, value).replace(",", "") == f"{said} x"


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


# The same amount written in words of its own: each part is said once, and an ending goes on the last word.
@pytest.mark.parametrize("language, written, value, said", [
    (MR, "₹12.50ला", "12.50", "बारा रुपये पन्नास पैशांना"),
    (MR, "₹12.50चे", "12.50", "बारा रुपये पन्नास पैशांचे"),
    (MR, "12.50 रुपयांचे", "12.50", "बारा रुपये पन्नास पैशांचे"),
    (MR, "500 रुपयांचे", "500", "पाचशे रुपयांचे"),
    (HI, "12 रुपये 50 पैसे", "12.50", "बारह रुपये पचास पैसे"),
    (GU, "₹12.50ના", "12.50", "બાર રૂપિયા પચાસ પૈસાના"),
    (EN, "50 rupees and 54 paise", "50.54", "fifty rupees and fifty four paise"),
    (EN, "50 dollars and 54 cents", "50.54", "fifty dollars and fifty four cents"),
    (EN, "50 paise", "0.50", "fifty paise"),
    (EN, "500₹", "500", "five hundred rupees"),
    (EN, "500$", "500", "five hundred dollars"),
    (EN, "5 US dollars", "5", "five dollars"),
])  # fmt: skip
def test_amount_each_part_is_said_once(language, written, value, said):
    assert free(written, language) == said
    assert tagged("amount", written, value, language).replace(",", "") == said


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


# ======================================================================================== RANGE


# 28 Dec, not in the table: two numbers with one unit are said with "to" between them and the unit once. Where
# the text writes the magnitude once, so does the voice: "₹1-2 lakh" is not one rupee.
@pytest.mark.parametrize("language, written, said", [
    (EN, "₹1-2 lakh", "one to two lakh rupees"),
    (HI, "₹1-2 लाख", "एक से दो लाख रुपये"),
    (MR, "₹1-2 लाख", "एक ते दोन लाख रुपये"),
    (GU, "₹1-2 લાખ", "એક થી બે લાખ રૂપિયા"),
    (EN, "₹500-700", "five hundred to seven hundred rupees"),
    (HI, "₹500-₹700", "पाँच सौ से सात सौ रुपये"),
    (MR, "₹500-700ला", "पाचशे ते सातशे रुपयांना"),
    (GU, "₹500-700ના", "પાંચસો થી સાતસો રૂપિયાના"),
    (EN, "$1-2 million", "one to two million dollars"),
    (HI, "₹1.5-2.5 लाख", "डेढ़ से ढाई लाख रुपये"),
    (EN, "₹1,000-2,000", "one thousand to two thousand rupees"),  # not "one to two thousand"
    (EN, "₹50,000-1 lakh", "fifty thousand to one lakh rupees"),
    (EN, "₹1-1.2 crore", "one crore to one crore twenty lakh rupees"),
    (EN, "10-12%", "ten to twelve percent"),
    (HI, "10-12%", "दस से बारह प्रतिशत"),
    (MR, "10-12%ने", "दहा ते बारा टक्क्यांनी"),
    (GU, "10-12%", "દસ થી બાર ટકા"),
    (EN, "10-12 people", "ten to twelve people"),
    (HI, "150-200 लोग", "डेढ़ सौ से दो सौ लोग"),
    (MR, "2.5-3.5 लाख लोक", "अडीच ते साडेतीन लाख लोक"),
    (GU, "2-3 દિવસ", "બે થી ત્રણ દિવસ"),
    (EN, "1.5-2.5 lakh people", "one and a half to two and a half lakh people"),
    # added on 28 Dec, 22:40
    (HI, "₹1,500-2,500", "डेढ़ हज़ार से ढाई हज़ार रुपये"),
    (HI, "₹1500-2000 करोड़", "डेढ़ हज़ार से दो हज़ार करोड़ रुपये"),
    (HI, "₹1.5-2.5 लाख करोड़", "डेढ़ से ढाई लाख करोड़ रुपये"),
    (EN, "₹1-2 lakh crore", "one to two lakh crore rupees"),
    (EN, "$1-2 trillion", "one to two trillion dollars"),
    (HI, "$1-2 ट्रिलियन", "एक से दो लाख करोड़ डॉलर"),
    (EN, "₹100-150 lakh", "one to one and a half crore rupees"),
    (EN, "5 kg-10 kg", "five to ten kg"),
    (EN, "5KG-10KG", "five to ten KG"),
    (HI, "5 किलो-10 किलो", "पाँच से दस किलो"),
    # the word instead of the hyphen
    (EN, "₹500 to 700", "five hundred to seven hundred rupees"),
    (EN, "₹1 to 2 lakh", "one to two lakh rupees"),
    (HI, "₹500 से ₹700", "पाँच सौ से सात सौ रुपये"),
    (MR, "₹1,500 ते 2,500", "दीड हजार ते अडीच हजार रुपये"),
    (GU, "₹1 થી 2 લાખ", "એક થી બે લાખ રૂપિયા"),
])  # fmt: skip
def test_range(language, written, said):
    assert free(written, language) == said
    # Tagged: the application marks the two numbers, each with its own value.
    spans = [CriticalSpan(kind=e.kind, value=e.value, char_start=e.char_start, char_end=e.char_end)
             for e in find_entities(written, language)]  # fmt: skip
    assert len(spans) == 2
    line = Utterance(id="r", language=language, text=written, spans=spans)
    voice = (load_capabilities(), "sarvam", "bulbul:v4-flash")
    assert make_plan(line, ListenerContext(), 1, *voice).text == said


# 28 Dec, the same for times and dates. One half of the day settles the other; with none, none is added.
# "10:30-11:30 AM becomes '10:30 to 11:30 in the morning' in the languages": the part of the day is said once
# when both times share it.
@pytest.mark.parametrize("language, written, said", [
    (HI, "10-12 बजे आएँ", "दस से बारह बजे आएँ"),
    (HI, "शाम 5-7 बजे आएँ", "शाम पाँच से सात बजे आएँ"),
    (HI, "5-7 PM को आएँ", "शाम पाँच से सात बजे आएँ"),
    (HI, "11 AM-2 PM", "सुबह ग्यारह से दोपहर दो बजे"),  # "AM-2" is not a code
    (HI, "10-14 बजे", "सुबह दस से दोपहर दो बजे"),
    (MR, "10-12 वाजता या", "दहा ते बारा वाजता या"),
    (MR, "10-12 वाजेपर्यंत", "दहा ते बारा वाजेपर्यंत"),
    (GU, "સાંજે 5-7 વાગ્યે", "સાંજે પાંચ થી સાત વાગ્યે"),
    (EN, "10-12 o'clock", "ten to twelve o'clock"),
    (EN, "5-7 PM", "five to seven in the evening"),
    (EN, "11-2 PM", "eleven in the morning to two in the afternoon"),
    (HI, "10-12 जनवरी को आएँ", "दस से बारह जनवरी को आएँ"),
    (MR, "10-12 जानेवारी", "दहा ते बारा जानेवारी"),
    (GU, "10-12 જાન્યુઆરી", "દસ થી બાર જાન્યુઆરી"),
    (EN, "10-12 January", "tenth to twelfth January"),
    (EN, "January 10-12, 2027", "tenth to twelfth January twenty twenty seven"),
    # added on 28 Dec, 22:40: minutes
    (EN, "10:30-11:30 AM", "ten thirty to eleven thirty in the morning"),
    (HI, "10:30-11:30 AM", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट तक"),
    (MR, "10:30-11:30 AM", "सकाळी दहा वाजून तीस मिनिटे ते अकरा वाजून तीस मिनिटांपर्यंत"),
    (GU, "10:30-11:30 AM", "સવારે દસ વાગીને ત્રીસ મિનિટ થી અગિયાર વાગીને ત્રીસ મિનિટ સુધી"),
    (HI, "10:30-11:30 बजे आएँ", "दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट तक आएँ"),
    (MR, "10:30-11:30 वाजेपर्यंत", "दहा तीस ते अकरा तीस वाजेपर्यंत"),
    (HI, "शाम 5:30-7:30 बजे", "शाम पाँच बजकर तीस मिनट से सात बजकर तीस मिनट तक"),
    (EN, "10-11:30 AM", "ten to eleven thirty in the morning"),
    (HI, "10-11:30 AM", "सुबह दस बजे से ग्यारह बजकर तीस मिनट तक"),
    (EN, "10:30 AM-2:30 PM", "ten thirty in the morning to two thirty in the afternoon"),
    (HI, "सुबह 10:30-दोपहर 2:30 बजे", "सुबह दस बजकर तीस मिनट से दोपहर दो बजकर तीस मिनट तक"),
    (HI, "11:45 PM-12:15 AM", "रात ग्यारह बजकर पैंतालीस मिनट से बारह बजकर पंद्रह मिनट तक"),
    (EN, "9.30-10.30 AM", "nine thirty to ten thirty in the morning"),
    (EN, "10:30-11:30", "ten thirty to eleven thirty"),  # nothing says which half of the day
    (EN, "22:00-06:00", "ten at night to six in the morning"),
    # the word instead of the hyphen
    (EN, "10:30 to 11:30 AM", "ten thirty to eleven thirty in the morning"),
    (HI, "5 से 7 PM", "शाम पाँच से सात बजे"),
    (EN, "10 to 12 January", "tenth to twelfth January"),
    # dates, each with its own month
    (EN, "27 December-2 January", "twenty seventh December to second January"),
    (HI, "27 दिसंबर-2 जनवरी", "सत्ताईस दिसंबर से दो जनवरी"),
    (MR, "27 डिसेंबर-2 जानेवारी", "सत्तावीस डिसेंबर ते दोन जानेवारी"),
    (GU, "27 ડિસેમ્બર-2 જાન્યુઆરી", "સત્તાવીસ ડિસેમ્બર થી બે જાન્યુઆરી"),
    (EN, "December 27-January 2, 2027", "twenty seventh December to second January twenty twenty seven"),
    (EN, "27/12/2026-02/01/2027",
     "twenty seventh December twenty twenty six to second January twenty twenty seven"),
    (HI, "जनवरी-मार्च", "जनवरी से मार्च"),
])  # fmt: skip
def test_range_of_hours_and_days(language, written, said):
    assert free(written, language) == said
    spans = [CriticalSpan(kind=e.kind, value=e.value, char_start=e.char_start, char_end=e.char_end)
             for e in find_entities(written, language)]  # fmt: skip
    assert len(spans) == 2
    line = Utterance(id="r", language=language, text=written, spans=spans)
    voice = (load_capabilities(), "sarvam", "bulbul:v4-flash")
    plan = make_plan(line, ListenerContext(), 1, *voice, style_options={"part_of_day": "text"})
    assert " ".join(plan.text.replace(",", "").split()) == said


# 29 Dec: a range that says minutes ends with "until" (तक, पर्यंत, સુધી), or the last minutes hang in the air.
# Not twice, and not before a word it does not go with. "दस से बारह बजे" needs none.
@pytest.mark.parametrize("language, written, said", [
    (HI, "सुबह 10:30-11:30 बजे आएँ", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट तक आएँ"),
    (HI, "10:30-11:30 AM तक आएँ", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट तक आएँ"),
    (HI, "10:30-11:30 AM के बीच आएँ", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट के बीच आएँ"),
    (HI, "10:30-11:30 AM को आएँ", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट तक आएँ"),
    (HI, "10:30 से 11:30 AM आएँ", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट तक आएँ"),
    (HI, "10:30-11:30 AM में आएँ", "सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट में आएँ"),
    (HI, "10:30-12 बजे आएँ", "दस बजकर तीस मिनट से बारह बजे तक आएँ"),
    (HI, "10-12 बजे आएँ", "दस से बारह बजे आएँ"),
    (MR, "10:30-11:30 AM या", "सकाळी दहा वाजून तीस मिनिटे ते अकरा वाजून तीस मिनिटांपर्यंत या"),
    (MR, "10:30-11:30 AM पर्यंत या", "सकाळी दहा वाजून तीस मिनिटे ते अकरा वाजून तीस मिनिटांपर्यंत या"),
    (MR, "10:30-11:30 AM दरम्यान या", "सकाळी दहा वाजून तीस मिनिटे ते अकरा वाजून तीस मिनिटांच्या दरम्यान या"),
    (MR, "10:30-12 वाजता या", "दहा वाजून तीस मिनिटे ते बारा वाजेपर्यंत या"),
    (GU, "10:30-11:30 AM આવો", "સવારે દસ વાગીને ત્રીસ મિનિટ થી અગિયાર વાગીને ત્રીસ મિનિટ સુધી આવો"),
    (GU, "10:30-11:30 AM સુધી આવો", "સવારે દસ વાગીને ત્રીસ મિનિટ થી અગિયાર વાગીને ત્રીસ મિનિટ સુધી આવો"),
    (GU, "10:30-11:30 AM વચ્ચે આવો", "સવારે દસ વાગીને ત્રીસ મિનિટ થી અગિયાર વાગીને ત્રીસ મિનિટ વચ્ચે આવો"),
    (GU, "10:30-12 વાગ્યે આવો", "દસ વાગીને ત્રીસ મિનિટ થી બાર વાગ્યા સુધી આવો"),
    (MR, "सकाळी 10-11 पर्यंत या", "सकाळी दहा ते अकरा वाजेपर्यंत या"),  # the text's own "until"
    (GU, "સવારે 10-11 સુધી આવો", "સવારે દસ થી અગિયાર વાગ્યા સુધી આવો"),
    # hours with only the part of the day to mark them, before a verb
    (HI, "शाम 5-7 आएँ", "शाम पाँच से सात बजे आएँ"),
    (MR, "संध्याकाळी 5-7 या", "संध्याकाळी पाच ते सात वाजता या"),
    (GU, "સાંજે 5-7 આવો", "સાંજે પાંચ થી સાત વાગ્યે આવો"),
])  # fmt: skip
def test_range_of_times_ends_with_until(language, written, said):
    test_range_of_hours_and_days(language, written, said)


# 29 Dec: the larger number may come first in money, percent and degrees, and a unit sign marks a range.
@pytest.mark.parametrize("language, written, said", [
    (EN, "₹700-500", "seven hundred to five hundred rupees"),
    (HI, "₹700-500 के बीच", "सात सौ से पाँच सौ रुपये के बीच"),
    (MR, "₹700-₹500", "सातशे ते पाचशे रुपये"),
    (GU, "₹700-500", "સાતસો થી પાંચસો રૂપિયા"),
    (EN, "₹700-500 per day", "seven hundred to five hundred rupees per day"),
    (EN, "₹20-15 lakh", "twenty to fifteen lakh rupees"),
    (EN, "₹1,600-1,200 crore", "one thousand six hundred to one thousand two hundred crore rupees"),
    (EN, "₹90000-70000", "ninety thousand to seventy thousand rupees"),  # not a phone number
    (EN, "12-10%", "twelve to ten percent"),
    (EN, "10-12°C", "ten to twelve°C"),
    (HI, "10-12°C रहेगा", "दस से बारह°C रहेगा"),
    (MR, "10-12 °C", "दहा ते बारा °C"),
    (GU, "12-10°C", "બાર થી દસ°C"),
    (EN, "10°C-12°C", "ten to twelve°C"),
    (EN, "10-12°F", "ten to twelve°F"),
    # two bare numbers with a word that goes with a range
    (EN, "from 9-5", "from nine to five"),
    (EN, "open 9-5 daily", "open nine to five daily"),
    (EN, "open 12-1", "open twelve to one"),
    (EN, "between 10-12", "between ten to twelve"),
    (HI, "दुकान 9-5 तक खुली है", "दुकान नौ से पाँच तक खुली है"),
    (HI, "10-12 के बीच आएँ", "दस से बारह के बीच आएँ"),
    (HI, "समय: 9-5", "समय: नौ से पाँच"),
    (MR, "9-5 दरम्यान या", "नऊ ते पाच दरम्यान या"),
    (GU, "9-5 વચ્ચે આવો", "નવ થી પાંચ વચ્ચે આવો"),
])  # fmt: skip
def test_range_by_its_unit_sign_or_the_word_beside_it(language, written, said):
    test_range_of_hours_and_days(language, written, said)  # it leaves out the pauses of the tagged path


# 29 Dec: days of the week and floors. In free text only, because an application cannot mark them. A short
# name is said in full, and an English one in the language of the line.
@pytest.mark.parametrize("language, written, said", [
    (EN, "Open Mon-Fri 9-5", "Open Monday to Friday nine to five"),
    (EN, "Monday \u2013 Thursday", "Monday to Thursday"),
    (HI, "सोमवार-शुक्रवार खुला है", "सोमवार से शुक्रवार खुला है"),
    (HI, "सोम-शनि 9-5", "सोमवार से शनिवार नौ से पाँच"),
    (HI, "Mon-Fri खुला है", "सोमवार से शुक्रवार खुला है"),
    (MR, "मंगळ-शुक्र", "मंगळवार ते शुक्रवार"),
    (MR, "सोमवार-शुक्रवारी या", "सोमवार ते शुक्रवारी या"),
    (GU, "સોમવાર-શુક્રવારે આવો", "સોમવાર થી શુક્રવારે આવો"),
    (GU, "સોમ-શનિ", "સોમવાર થી શનિવાર"),
    (EN, "5th-7th floor", "fifth to seventh floor"),
    (EN, "5-7th floor", "fifth to seventh floor"),
    (EN, "21st-45th floor", "twenty first to forty fifth floor"),
    (HI, "5th-7th floor पर", "5th से 7th floor पर"),  # "2nd" too stays as written in these lines
    (HI, "5वीं-7वीं मंज़िल", "पाँचवीं से सातवीं मंज़िल"),
    (MR, "5व्या-7व्या मजल्यावर", "पाचव्या ते सातव्या मजल्यावर"),
    (GU, "5મા-7મા માળે", "પાંચમા થી સાતમા માળે"),
    # these stay
    (EN, "Mon-Wed-Fri", "Mon-Wed-Fri"),
    (EN, "sun-dried", "sun-dried"),
    (EN, "9-5", "nine-five"),
    (EN, "open 24-7", "open twenty four-seven"),
    (EN, "from his 9-5 job", "from his nine-five job"),
    (EN, "from room 10-12", "from room ten-twelve"),
    (HI, "रवि 9-5", "रवि नौ-पाँच"),  # a person's name
    (EN, "₹500-200 people", "five hundred rupees-two hundred people"),
    (EN, "₹999-12 months", "nine hundred and ninety nine rupees-twelve months"),
    (EN, "between 2020-2025", "between twenty twenty to twenty twenty five"),
])  # fmt: skip
def test_range_of_weekdays_and_floors(language, written, said):
    assert free(written, language) == said


# 28 Dec, 22:40: a code word before and a time word after. The time word wins, because it belongs to the
# number it follows and says nothing about a code. Without one the code word decides.
@pytest.mark.parametrize("language, written, said", [
    (HI, "OTP 10-12 बजे के बीच आएगा", "OTP दस से बारह बजे के बीच आएगा"),
    (MR, "OTP 10-12 वाजता", "OTP दहा ते बारा वाजता"),
    (GU, "OTP 10-12 વાગ્યે", "OTP દસ થી બાર વાગ્યે"),
    (EN, "OTP 10-11 AM", "OTP ten to eleven in the morning"),
    (HI, "OTP 10-12 है", "OTP एक शून्य डैश, एक दो है"),
    (HI, "सेक्टर 5 से 7 बजे निकलें", "सेक्टर पाँच से सात बजे निकलें"),  # "from sector 5 at 7": no range
])  # fmt: skip
def test_code_word_before_and_time_word_after(language, written, said):
    assert free(written, language, repeat=False) == said


# Years: "2026-27" is said as years, in free text only.
@pytest.mark.parametrize("language, written, said", [
    (EN, "FY 2026-27", "FY twenty twenty six to twenty seven"),
    (HI, "वर्ष 2026-27 में", "वर्ष दो हज़ार छब्बीस से सत्ताईस में"),
    (EN, "2000-2500 people", "two thousand to two and a half thousand people"),
])  # fmt: skip
def test_range_of_years(language, written, said):
    assert free(written, language) == said


# An application's own hours are 24-hour ones, so they say the half of the day the text leaves out.
def test_range_of_hours_marked_by_the_application():
    text = "10-12 बजे आएँ"
    spans = [CriticalSpan(kind="time", value="22:00", char_start=0, char_end=2),
             CriticalSpan(kind="time", value="00:00", char_start=3, char_end=9)]  # fmt: skip
    line = Utterance(id="r", language=HI, text=text, spans=spans)
    plan = make_plan(line, ListenerContext(), 1, load_capabilities(), "sarvam", "bulbul:v4-flash")
    assert " ".join(plan.text.replace(",", "").split()) == "रात दस से बारह बजे आएँ"


# A hyphen in a code, a phone number, a date or after a label ("room", "code") is not a range.
@pytest.mark.parametrize("language, written, said", [
    (EN, "code 10-12 now", "code one zero dash, one two now"),
    (HI, "कोड 10-12 है", "कोड एक शून्य डैश, एक दो है"),
    (EN, "KE-22-33 bags", "K E dash, two two dash, three three bags"),
    (EN, "98765-43210 calls", "nine eight seven six five, four three two one zero calls"),
    (EN, "10-12-2027", "tenth December twenty twenty seven"),
    (EN, "12-10 January", "twelve-ten January"),
    (EN, "room 10-12 people", "room ten-twelve people"),
    (EN, "9-5 job", "nine-five job"),  # the second number is smaller
    (EN, "10-12 is taken", "ten-twelve is taken"),  # nothing says what is counted
    # added on 28 Dec, 22:40
    (EN, "98765\u201343210 calls", "nine eight seven six five, four three two one zero calls"),  # an en dash
    (EN, "98765 - 43210", "nine eight seven six five, four three two one zero"),
    (EN, "1800-22-4444", "one eight zero zero, two two, four four four four"),
    (EN, "KE\u201322\u201333", "K E dash, two two dash, three three"),
    (EN, "ref 10-12", "ref one zero dash, one two"),
    (EN, "code AM-8X89-851", "code A M dash, eight X, eight nine dash, eight five one"),  # not a time
    (EN, "account 1234-5678", "account one two three four dash, five six seven eight"),
    (EN, "1234-5678-9012", "one two three four dash, five six seven eight dash, nine zero one two"),
    (EN, "Pay ₹500 to 700 people", "Pay five hundred rupees to seven hundred people"),
    (HI, "10:30 से 2 घंटे", "दस बजकर तीस मिनट से दो घंटे"),
])  # fmt: skip
def test_not_a_range(language, written, said):
    assert free(written, language, repeat=False) == said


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
    ("सकाळी 10:20 वाजता नंतर", "सकाळी दहा वाजून वीस मिनिटांनंतर"),
    ("वेळ 6:45 PM", "वेळ संध्याकाळी सहा वाजून पंचेचाळीस मिनिटे"),  # no "at" in the text
])  # fmt: skip
def test_time_marathi_at(written, said):
    assert free(written, MR) == said


# 28 Dec, the same in Hindi: "10:15 बजे" means "at 10:15", so "मिनट" is followed by पर. Not before another
# postposition, and not where the sentence says what the time is.
@pytest.mark.parametrize("written, said", [
    ("जाँच 10:15 बजे तय है", "जाँच दस बजकर पंद्रह मिनट पर तय है"),
    ("जाँच सुबह 10:15 बजे तय है", "जाँच सुबह दस बजकर पंद्रह मिनट पर तय है"),
    ("जाँच 10:15 AM बजे है", "जाँच सुबह दस बजकर पंद्रह मिनट पर है"),
    ("5:30 बजे शाम को आएँ", "शाम पाँच बजकर तीस मिनट पर आएँ"),
    ("सुबह 10:00 बजे आएँ", "सुबह दस बजे आएँ"),  # बजे is still there
    ("सुबह 10:15 बजे से पहले", "सुबह दस बजकर पंद्रह मिनट से पहले"),
    ("सुबह 10:15 बजे तक", "सुबह दस बजकर पंद्रह मिनट तक"),
    ("सुबह 10:15 बजे वाली बस", "सुबह दस बजकर पंद्रह मिनट वाली बस"),
    ("नया समय रात 12:50 बजे है", "नया समय रात बारह बजकर पचास मिनट है"),
    ("जाँच 10:15 AM है", "जाँच सुबह दस बजकर पंद्रह मिनट है"),  # no "at" in the text
    ("सुबह 10:15 बजे", "सुबह दस बजकर पंद्रह मिनट"),  # a time on its own
    ("मिलते हैं सुबह 10:15 बजे।", "मिलते हैं सुबह दस बजकर पंद्रह मिनट पर।"),
])  # fmt: skip
def test_time_hindi_at(written, said):
    assert free(written, HI) == said


# 28 Dec: a word for "at" after AM or PM is said by the time itself, and not left behind it.
@pytest.mark.parametrize("language, written, said", [
    (HI, "जाँच 10:15 AM को तय है", "जाँच सुबह दस बजकर पंद्रह मिनट पर तय है"),
    (HI, "10 AM को आएँ", "सुबह दस बजे आएँ"),
    (HI, "शाम 6:45 को आएँ", "शाम छह बजकर पैंतालीस मिनट पर आएँ"),
    (MR, "10:15 AM ला या", "सकाळी दहा वाजून पंधरा मिनिटांनी या"),
    (GU, "10:15 AM પર આવો", "સવારે દસ વાગીને પંદર મિનિટે આવો"),
    (GU, "10:15 AMએ આવો", "સવારે દસ વાગીને પંદર મિનિટે આવો"),
])  # fmt: skip
def test_time_with_a_word_for_at(language, written, said):
    assert free(written, language) == said


# 29 Dec: before a word for after, before, until or from, the time takes the form that word needs, and a clock
# word that is written before it is not said a second time. Hindi needs no change.
@pytest.mark.parametrize("language, written, said", [
    (GU, "10:30 વાગ્યા પછી આવો", "દસ વાગીને ત્રીસ મિનિટ પછી આવો"),
    (GU, "10:30 વાગ્યા પહેલાં આવો", "દસ વાગીને ત્રીસ મિનિટ પહેલાં આવો"),
    (GU, "10:30 AM પછી આવો", "સવારે દસ વાગીને ત્રીસ મિનિટ પછી આવો"),
    (GU, "10:30 AM સુધી આવો", "સવારે દસ વાગીને ત્રીસ મિનિટ સુધી આવો"),
    (GU, "10:30 AMથી ખુલ્લું", "સવારે દસ વાગીને ત્રીસ મિનિટથી ખુલ્લું"),
    (GU, "સવારે 10:07 વાગ્યાથી ખુલ્લું", "સવારે દસ વાગીને સાત મિનિટથી ખુલ્લું"),
    (GU, "સવારે 10:30 વાગ્યાથી ખુલ્લું", "સવારે દસ ત્રીસ વાગ્યાથી ખુલ્લું"),
    (GU, "સવારે 9.30 વાગ્યા પછી આવો", "સવારે નવ વાગીને ત્રીસ મિનિટ પછી આવો"),
    (GU, "10:30 વાગ્યા પર આવો", "દસ વાગીને ત્રીસ મિનિટે આવો"),  # "at"
    (GU, "10 AM પછી આવો", "સવારે દસ વાગ્યા પછી આવો"),
    (GU, "10 વાગ્યા પહેલાં આવો", "દસ વાગ્યા પહેલાં આવો"),
    (MR, "10:30 नंतर या", "दहा वाजून तीस मिनिटांनंतर या"),
    (MR, "10:30 वाजता नंतर या", "दहा वाजून तीस मिनिटांनंतर या"),
    (MR, "10:30 AM च्या आधी या", "सकाळी दहा वाजून तीस मिनिटांआधी या"),
    (MR, "10:30 AM पूर्वी या", "सकाळी दहा वाजून तीस मिनिटांपूर्वी या"),
    (MR, "10:30 AM पर्यंत या", "सकाळी दहा वाजून तीस मिनिटांपर्यंत या"),
    (MR, "10:30 पासून सुरू", "दहा वाजून तीस मिनिटांपासून सुरू"),
    (MR, "10:30 AM ची बस", "सकाळी दहा वाजून तीस मिनिटांची बस"),
    (MR, "10:30 वाजल्यानंतर या", "दहा तीस वाजल्यानंतर या"),
    (MR, "संध्याकाळी 5:07 वाजेपर्यंत या", "संध्याकाळी पाच वाजून सात मिनिटांपर्यंत या"),
    (MR, "10 AM नंतर या", "सकाळी दहा वाजल्यानंतर या"),
    (MR, "10 AM पर्यंत या", "सकाळी दहा वाजेपर्यंत या"),
    (MR, "10 AM पूर्वी या", "सकाळी दहा वाजण्यापूर्वी या"),
    (HI, "10:30 बजे के बाद आएँ", "दस बजकर तीस मिनट के बाद आएँ"),
    (HI, "10:30 AM से पहले आएँ", "सुबह दस बजकर तीस मिनट से पहले आएँ"),
    (HI, "10:30 बजे तक आएँ", "दस बजकर तीस मिनट तक आएँ"),
    (HI, "सुबह 10:30 बजे से खुला है", "सुबह दस बजकर तीस मिनट से खुला है"),
    (HI, "10 बजे के बाद आएँ", "दस बजे के बाद आएँ"),
])  # fmt: skip
def test_time_before_a_word_for_after_before_until_or_from(language, written, said):
    assert free(written, language) == said
    # Tagged: as `find_entities` marks it, the clock word included, and the figures alone.
    entity = find_entities(written, language)[0]
    figures = re.search(r"[\d:.]+", written)[0]
    for marked in (written[entity.char_start : entity.char_end], figures):
        start = written.index(marked)
        span = CriticalSpan(kind="time", value=entity.value, char_start=start, char_end=start + len(marked))
        line = Utterance(id="r", language=language, text=written, spans=[span])
        voice = (load_capabilities(), "sarvam", "bulbul:v4-flash")
        plan = make_plan(line, ListenerContext(), 1, *voice, style_options={"part_of_day": "text"})
        assert " ".join(plan.text.replace(",", "").split()) == said


# The same for a range of times.
@pytest.mark.parametrize("language, written, said", [
    (GU, "10:30-11:30 વાગ્યા સુધી", "દસ વાગીને ત્રીસ મિનિટ થી અગિયાર વાગીને ત્રીસ મિનિટ સુધી"),
    (GU, "10-12 વાગ્યા પછી આવો", "દસ થી બાર વાગ્યા પછી આવો"),
    (GU, "10:30-11:30 AM પછી આવો", "સવારે દસ વાગીને ત્રીસ મિનિટ થી અગિયાર વાગીને ત્રીસ મિનિટ પછી આવો"),
    (MR, "10:30-11:30 AM नंतर या", "सकाळी दहा वाजून तीस मिनिटे ते अकरा वाजून तीस मिनिटांनंतर या"),
    (MR, "10-12 वाजता नंतर या", "दहा ते बारा वाजल्यानंतर या"),
    (MR, "5:05-6:07 वाजेपर्यंत", "पाच वाजून पाच मिनिटे ते सहा वाजून सात मिनिटांपर्यंत"),
])  # fmt: skip
def test_range_of_times_before_such_a_word(language, written, said):
    test_range_of_hours_and_days(language, written, said)


# Marathi and Gujarati, with the part of the day on either side.
@pytest.mark.parametrize("language, written, said", [
    (MR, "5:30 वाजता संध्याकाळी या", "संध्याकाळी पाच वाजून तीस मिनिटांनी या"),
    (GU, "સવારે 10:15 વાગ્યે આવો", "સવારે દસ વાગીને પંદર મિનિટે આવો"),  # મિનિટે is "at"
    (GU, "10:15 વાગ્યે આવો", "દસ વાગીને પંદર મિનિટે આવો"),
])  # fmt: skip
def test_time_at_is_kept(language, written, said):
    assert free(written, language) == said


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


# A marked time is a 24-hour one and says it, unless its value was only read from the text (`natspeak say`).
@pytest.mark.parametrize("written, value, from_value, from_text", [
    ("10:15", "10:15", "सुबह दस बजकर पंद्रह मिनट", "दस बजकर पंद्रह मिनट"),
    ("6:45", "18:45", "शाम छह बजकर पैंतालीस मिनट", "शाम छह बजकर पैंतालीस मिनट"),
    ("10:15 AM", "10:15", "सुबह दस बजकर पंद्रह मिनट", "सुबह दस बजकर पंद्रह मिनट"),
    ("18:45", "18:45", "शाम छह बजकर पैंतालीस मिनट", "शाम छह बजकर पैंतालीस मिनट"),
])  # fmt: skip
def test_time_half_of_the_day_from_the_value_or_the_text(written, value, from_value, from_text):
    assert tagged("time", written, value, HI) == from_value
    assert tagged("time", written, value, HI, part_of_day="text") == from_text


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


# 28 Dec: the words stay the language's own after a miss too. A code or phone is then said in smaller groups,
# and last one character at a time. Until 28 Dec the last try was in English ("five B five P").
@pytest.mark.parametrize("language, kind, written, tries", [
    (HI, "code", "5B5P", ["पाँच B पाँच P", "पाँच B, पाँच P", "पाँच, B, पाँच, P"]),
    (MR, "code", "5B5P", ["पाच B पाच P", "पाच B, पाच P", "पाच, B, पाच, P"]),
    (GU, "code", "5B5P", ["પાંચ B પાંચ P", "પાંચ B, પાંચ P", "પાંચ, B, પાંચ, P"]),
    (HI, "phone", "98440 01177", [
        "नौ आठ चार चार शून्य, शून्य एक एक सात सात", "नौ आठ, चार चार शून्य, शून्य एक, एक सात सात",
        "नौ, आठ, चार, चार, शून्य, शून्य, एक, एक, सात, सात"]),
    (HI, "amount", "₹1.5 लाख", [
        "डेढ़ लाख रुपये", "एक लाख पचास हज़ार रुपये", "एक लाख, पचास हज़ार रुपये"]),
    (HI, "quantity", "7.5", ["साढ़े सात", "सात पॉइंट पाँच"]),
    (EN, "quantity", "7.5", ["seven and a half", "seven point five"]),
])  # fmt: skip
def test_what_is_said_after_a_miss_stays_in_the_language(language, kind, written, tries):
    value = {"₹1.5 लाख": "150000"}.get(written, written.replace(" ", ""))
    said = [" ".join(f.text.split()) for f in forms(kind, value, language, written)]
    assert said == tries
    for n, text in enumerate(tries):
        assert text in tagged_line(f"{written} x", language, kind, written, value, form=n)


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
    plan = make_plan(line, ListenerContext(), 1, load_capabilities(), "sarvam", "bulbul:v4-flash")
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


# Since 28 Dec, 22:00 a quantity and an amount use the same words at every size.
def test_a_quantity_and_an_amount_sound_alike():
    assert free("1.5 लाख गाड़ियाँ, ₹1.5 लाख", HI) == "डेढ़ लाख गाड़ियाँ, डेढ़ लाख रुपये"
    assert free("2,500 गाड़ियाँ, ₹2,500", HI) == "ढाई हज़ार गाड़ियाँ, ढाई हज़ार रुपये"
    assert free("2,500 गाड्या, ₹2,500", MR) == "अडीच हजार गाड्या, अडीच हजार रुपये"
    assert free("2,500 ગાડી, ₹2,500", GU) == "અઢી હજાર ગાડી, અઢી હજાર રૂપિયા"
    assert free("2,500 cars, ₹2,500", EN) == "two and a half thousand cars, two and a half thousand rupees"


# "English keeps a written 3.45 lakh as 'three point four five lakh'. Number system as for amounts, with no
#  currency signal."
@pytest.mark.parametrize("language, written, value, said", [
    (EN, "3.45 lakh", "345000", "three point four five lakh"),
    (EN, "3,45,000", "345000", "three lakh forty five thousand"),
    (EN, "345,000", "345000", "three hundred and forty five thousand"),
    (EN, "345000", "345000", "three lakh forty five thousand"),
])  # fmt: skip
def test_quantity_english(language, written, value, said):
    assert free(written, language) == said
    assert tagged("quantity", written, value, language) == said


# 28 Dec: "keep half/quarter words even beyond 1 lakh. also make it true for english too".
@pytest.mark.parametrize("language, written, value, said", [
    (EN, "1.5 lakh", "150000", "one and a half lakh"),
    (EN, "1,50,000", "150000", "one and a half lakh"),
    (EN, "1.25 lakh", "125000", "one and a quarter lakh"),
    (EN, "1.75 lakh", "175000", "one and three quarter lakh"),
    (EN, "3.5 crore", "35000000", "three and a half crore"),
    (EN, "3,50,00,000", "35000000", "three and a half crore"),
    (EN, "1.5 million", "1500000", "one and a half million"),
    (EN, "1,250,000", "1250000", "one and a quarter million"),
    (EN, "2.5 billion", "2500000000", "two and a half billion"),
    (EN, "2.5 thousand", "2500", "two and a half thousand"),
    (EN, "2,500", "2500", "two and a half thousand"),
    (EN, "12,500", "12500", "twelve and a half thousand"),
    # Kept plain, because it is not English: half and quarter hundreds, quarter thousands, parts of one.
    (EN, "150", "150", "one hundred and fifty"),
    (EN, "1.25 thousand", "1250", "one point two five thousand"),
    (EN, "1,250", "1250", "one thousand two hundred and fifty"),
    (EN, "0.5 million", "500000", "zero point five million"),
    # A magnitude that is written stays the one that is said.
    (EN, "150 lakh", "15000000", "one hundred and fifty lakh"),
    (EN, "2500 crore", "25000000000", "two thousand five hundred crore"),
])  # fmt: skip
def test_quantity_english_half_words_with_a_magnitude(language, written, value, said):
    assert free(written, language) == said
    assert tagged("quantity", written, value, language) == said
    figures, _, word = written.partition(" ")
    if word:  # the figures alone are marked, and the word stays in the text
        assert tagged_line(f"{written} cars", language, "quantity", figures, value) == f"{said} cars"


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


# 28 Dec, English: "nine and a half hours". With nothing before the point it stays "zero point five".
@pytest.mark.parametrize("language, written, value, said", [
    (EN, "9.5 hours", "9.5", "nine and a half hours"),
    (EN, "1.5 kg", "1.5", "one and a half kg"),
    (EN, "1.25 kg", "1.25", "one and a quarter kg"),
    (EN, "1.75 kg", "1.75", "one and three quarters kg"),
    (EN, "0.5 kg", "0.5", "zero point five kg"),
    (EN, "0.25 kg", "0.25", "zero point two five kg"),
    (EN, "120.5 kg", "120.5", "one hundred and twenty point five kg"),  # 100 and over, as in Hindi
    (EN, "5.7 kilos", "5.7", "five point seven kilos"),
])  # fmt: skip
def test_quantity_english_half_and_quarter_words(language, written, value, said):
    assert free(written, language) == said
    assert tagged("quantity", written, value, language) == said


# "Every other decimal: 'point' in all four languages (पॉइंट, પોઇન્ટ), then the digits one at a time."
@pytest.mark.parametrize("language, written, said", [
    (HI, "7.54", "सात पॉइंट पाँच चार"),
    (HI, "120.5", "एक सौ बीस पॉइंट पाँच"),  # 100 and over: no half word
    (MR, "7.54", "सात पॉइंट पाच चार"),
    (GU, "7.54", "સાત પોઇન્ટ પાંચ ચાર"),
    (EN, "7.54", "seven point five four"),
])  # fmt: skip
def test_quantity_point(language, written, said):
    assert free(written, language) == said
    assert tagged("quantity", written, written, language) == said


@pytest.mark.parametrize("language, written, said", [
    (HI, "7.5%", "साढ़े सात प्रतिशत"), (MR, "7.6%", "सात पॉइंट सहा टक्के"), (GU, "7.6%", "સાત પોઇન્ટ છ ટકા"),
    (EN, "7.5%", "seven and a half percent"), (EN, "7.6%", "seven point six percent"),
])  # fmt: skip
def test_quantity_percent(language, written, said):
    assert free(written, language) == said
    assert tagged("quantity", written, written.strip("%"), language) == said


# 28 Dec, not in the table: a Marathi ending on a percent. 7.5%ने is "साडेसात टक्क्यांनी"; one percent is टक्का.
@pytest.mark.parametrize("language, written, value, said", [
    (MR, "7.5%ने", "7.5", "साडेसात टक्क्यांनी"),
    (MR, "10%ला", "10", "दहा टक्क्यांना"),
    (MR, "10%चे", "10", "दहा टक्क्यांचे"),
    (MR, "10% ची", "10", "दहा टक्क्यांची"),
    (MR, "10%पर्यंत", "10", "दहा टक्क्यांपर्यंत"),
    (MR, "100%ने", "100", "शंभर टक्क्यांनी"),
    (MR, "10%च", "10", "दहा टक्केच"),
    (MR, "1%", "1", "एक टक्का"),
    (MR, "1%ने", "1", "एक टक्क्याने"),
    (HI, "7.5%की", "7.5", "साढ़े सात प्रतिशत की"),
    (GU, "7.5%નો", "7.5", "સાડા સાત ટકાનો"),
])  # fmt: skip
def test_quantity_percent_with_an_ending(language, written, value, said):
    marked = written[: written.index("%") + 1]
    assert free(f"{written} x", language) == f"{said} x"
    assert tagged_line(f"{written} x", language, "quantity", marked, value) == f"{said} x"


# ======================================================================================== the seven faults


# What the free-text path got wrong on 27 Dec, and says now.
@pytest.mark.parametrize("language, written, said", [
    (EN, "345,000", "three hundred and forty five thousand"),
    (EN, "1,350,000", "one million three hundred and fifty thousand"),
    (EN, "$1,250.54", "one thousand two hundred and fifty dollars and fifty four cents"),
    (EN, "2027-01-09", "ninth January twenty twenty seven"),
    (HI, "₹3.45 लाख", "तीन लाख पैंतालीस हज़ार रुपये"),
    (HI, "REF66129 लाएँ।", "R E F, छह छह एक, दो नौ लाएँ। फिर से, R E F, छह छह एक, दो नौ।"),
    (HI, "6:45 PM पर", "शाम छह बजकर पैंतालीस मिनट पर"),
    (GU, "6:45 PM પહેલાં", "સાંજે છ વાગીને પિસ્તાલીસ મિનિટ પહેલાં"),
    (EN, "3/4 of it", "three by four of it"),
])  # fmt: skip
def test_the_faults_found_on_27_december(language, written, said):
    assert free(written, language) == said


# 28 Dec: this style is the default everywhere a caller names none. The benchmark names v1, the older one.
def test_natural_speech_is_the_default():
    assert normalize("345,000", EN) == normalize("345,000", EN, style="v3")
    assert normalize("345,000", EN, style="v1").text == "three lakh forty five thousand"
    assert normalize("6:45 PM", HI, style="v1").text == "छह बजकर पैंतालीस मिनट PM"
    span = CriticalSpan(kind="code", value="AB12", char_start=0, char_end=5)
    line = Utterance(id="r", language=EN, text="AB-12", spans=[span])
    voice = (load_capabilities(), "sarvam", "bulbul:v4-flash")
    plans = [make_plan(line, ListenerContext(), 1, *voice, **how) for how in ({}, {"style": "v3"})]
    assert plans[0] == plans[1] and plans[0].style == "v3"


@pytest.mark.parametrize("bad", [{"clock": "quarters"}, {"date_order": "DYM"}, {"number_system": "indian"}])
def test_an_unknown_option_is_refused(bad):
    with pytest.raises(ValueError):
        free("9:30", EN, **bad)
