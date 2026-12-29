"""The scoring matcher must find every value that natural speech (style v3) says, or a later score undercounts
it.

The wordings themselves are in test_natural_speech.py. Here each value is said in style v3 and looked for with
`strict=True`, the rule the scores use.
"""

from __future__ import annotations

import pytest

from natspeak.text.entities import match
from natspeak.text.normalize import normalize
from natspeak.text.style_v3 import forms

LANGUAGES = ("hi-IN", "mr-IN", "gu-IN", "en-IN")

# (kind, as written, canonical value)
VALUES = [
    ("amount", "₹500", "500"),
    ("amount", "₹3,45,000", "345000"),
    ("amount", "₹345,000", "345000"),
    ("amount", "₹1,250,000", "1250000"),
    ("amount", "₹1,50,000", "150000"),
    ("amount", "₹2,00,00,000", "20000000"),
    ("amount", "₹1,250.54", "1250.54"),
    ("amount", "₹12.50", "12.50"),
    ("amount", "₹0.75", "0.75"),
    ("amount", "₹96.725", "96.725"),
    ("date", "09/01/2027", "2027-01-09"),
    ("date", "2027-12-31", "2027-12-31"),
    ("time", "6:45 PM", "18:45"),
    ("time", "4:30 PM", "16:30"),
    ("time", "4:30 AM", "04:30"),
    ("time", "12:50 AM", "00:50"),
    ("time", "12:05 PM", "12:05"),
    ("time", "9:00 AM", "09:00"),
    ("time", "8:15 PM", "20:15"),
    ("phone", "98440 01177", "9844001177"),
    ("phone", "9876543210", "9876543210"),
    ("phone", "+91 98765 43210", "9876543210"),
    ("phone", "1800 102 030", "1800102030"),
    ("phone", "022 4100 8800", "02241008800"),
    ("code", "REF66129", "REF66129"),
    ("code", "KE-2F2L-0077", "KE2F2L0077"),
    ("code", "MH 07 QZ 3151", "MH07QZ3151"),
    ("code", "INV/27/A_B.12", "INV27AB12"),
    ("code", "4554", "4554"),
    ("quantity", "45", "45"),
    ("quantity", "150", "150"),
    ("quantity", "175", "175"),
    ("quantity", "225", "225"),
    ("quantity", "350", "350"),
    ("quantity", "2,500", "2500"),
    ("quantity", "1,25,000", "125000"),
    ("quantity", "1,50,000", "150000"),
    ("quantity", "345,000", "345000"),
    ("quantity", "3,50,00,000", "35000000"),
    ("quantity", "0.25", "0.25"),
    ("quantity", "0.5", "0.5"),
    ("quantity", "0.75", "0.75"),
    ("quantity", "1.25", "1.25"),
    ("quantity", "1.5", "1.5"),
    ("quantity", "2.5", "2.5"),
    ("quantity", "7.25", "7.25"),
    ("quantity", "7.5", "7.5"),
    ("quantity", "7.75", "7.75"),
    ("quantity", "7.54", "7.54"),
    ("quantity", "120.5", "120.5"),
]


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("kind, written, value", VALUES)
def test_the_matcher_finds_the_value(kind, written, value, language):
    said = " ".join(forms(kind, value, language, written)[0].text.split())
    assert match(kind, value, said, language, strict=True).found, said


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("kind, written, value", [v for v in VALUES if v[0] in ("phone", "code")])
def test_the_matcher_finds_a_value_said_twice(kind, written, value, language):
    sentence = f"{'OTP ' if value == '4554' else ''}{written}. OK."
    said = normalize(sentence, language, style="v3").text
    assert match(kind, value, said, language, strict=True).found, said


# The matcher wants "$" on a value in dollars.
@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("written, value", [
    ("$1,250.54", "$1250.54"), ("$500", "$500"), ("$1.5 trillion", "$1500000000000"),
])
def test_the_matcher_finds_dollars(written, value, language):
    said = normalize(written, language, style="v3").text
    assert match("amount", value, said, language, strict=True).found, said


@pytest.mark.parametrize("language, written, value", [
    ("hi-IN", "3.45 लाख", "345000"), ("mr-IN", "3.45 लाख", "345000"), ("gu-IN", "3.45 લાખ", "345000"),
    ("en-IN", "3.45 lakh", "345000"), ("en-IN", "1.5 million", "1500000"),
])  # fmt: skip
def test_the_matcher_finds_a_written_magnitude(language, written, value):
    said = forms("quantity", value, language, written)[0].text
    assert match("quantity", value, said, language, strict=True).found, said
