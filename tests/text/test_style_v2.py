"""Style v2's groups, half words and rupee break. Whether they sound right needs a native speaker."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest

from natspeak.text import spoken
from natspeak.text.entities import match
from natspeak.text.style_v2 import GAP, HALVES, INNER, forms, half_words, layout

LANGS = ("hi-IN", "mr-IN", "gu-IN", "en-IN")


@pytest.mark.parametrize("kind, value, surface, want", [
    ("code", "KA03ZT9090", "KA 03 ZT 9090", [[2], [2], [2], [4]]),
    ("code", "KE2F2L0077", "KE-2F2L-0077", [[2], [4], [4]]),
    ("phone", "9123450078", "91234 50078", [[5], [5]]),
    ("phone", "919876543210", "+91 98765 43210", [[2], [5], [5]]),
    ("phone", "02241008800", "022 4100 8800", [[3], [4], [4]]),
    ("code", "RCT900412", "RCT-900412", [[3], [3, 3]]),  # the short break inside a long written group
    ("code", "KA03ZT9090", "KA03ZT9090", [[2], [2], [2], [4]]),  # a plate with no gap
    ("code", "MH4A1234", "MH4A1234", [[2], [1], [1], [4]]),
    ("code", "REF66129", "REF66129", [[3], [3], [2]]),
    ("code", "KE2F2L0077", "KE2F2L0077", [[2], [4], [4]]),
    ("code", "K7B4M9", "K7B4M9", [[3], [3]]),
    ("code", "TKT4471B", "TKT4471B", [[3], [5]]),  # no lone last character
    ("code", "4471B", "4471-B", [[5]]),
    ("code", "ABC", "A B C", [[3]]),
    ("phone", "9123450078", "9123450078", [[3], [3], [4]]),
])  # fmt: skip
def test_groups_follow_the_written_format(kind, value, surface, want):
    assert layout(kind, value, surface) == want


def test_no_gap_never_leaves_a_character_alone_and_nothing_is_lost():
    rng = random.Random(7)
    for _ in range(3000):
        value = "".join(rng.choice("ABK0279") for _ in range(rng.randint(2, 14)))
        parts = layout("code", value, value)
        sizes = [n for p in parts for n in p]
        assert sum(sizes) == len(value)
        # Only the fixed shape of a number plate may hold a group of one.
        plate = value[:2].isalpha() and value[-4:].isdigit() and len(parts) == 4
        assert min(sizes) > 1 or plate, (value, sizes)


@pytest.mark.parametrize("language", LANGS)
def test_every_form_of_a_code_keeps_the_written_gaps(language):
    said = forms("code", "KE2F2L0077", language, "KE-2F2L-0077")
    assert len(said) >= 2
    for f in said:
        ends, at = set(), 0
        for n in f.sizes:
            at += n
            ends.add(at)
        assert {2, 6, 10} <= ends
        assert f.text.count(GAP) == 2
        assert "K E" in f.text
    assert all("R E F" + GAP in f.text for f in forms("code", "REF66129", language, "REF66129"))


@pytest.mark.parametrize("language", LANGS)
def test_phones_are_one_digit_at_a_time(language):
    digits = set(spoken.TABLES[spoken.lang_code(language)][:10]) | set(spoken.EN[:10])
    for value, surface in (("9874475500", "98744 75500"), ("9874475500", "9874475500"),
                           ("18001022233", "1800 102 2233")):  # fmt: skip
        for f in forms("phone", value, language, surface):
            words = f.text.replace(",", " ").split()
            assert len(words) == len(value)
            assert set(words) <= digits  # no number words, no "double"


HALF = {
    "hi-IN": {"1.5": "डेढ़", "2.5": "ढाई", "4.5": "साढ़े चार", "3.25": "सवा तीन", "3.75": "पौने चार",
              "1.25": "सवा", "1.75": "पौने दो"},
    "mr-IN": {"1.5": "दीड", "2.5": "अडीच", "4.5": "साडेचार", "3.25": "सव्वा तीन", "3.75": "पावणे चार"},
    "gu-IN": {"1.5": "દોઢ", "2.5": "અઢી", "4.5": "સાડા ચાર", "3.25": "સવા ત્રણ", "3.75": "પોણા ચાર"},
}  # fmt: skip


@pytest.mark.parametrize("language, value, want", [(k, v, w) for k, d in HALF.items() for v, w in d.items()])
def test_half_and_quarter_words(language, value, want):
    assert half_words(value, language) == want
    assert forms("quantity", value, language)[0].text == want
    lakhs = str(int(Decimal(value) * 100_000))
    text = forms("amount", lakhs, language)[0].text
    assert text.startswith(want + " ")
    assert match("amount", lakhs, text, language, strict=True).found


def test_half_words_are_not_used_elsewhere():
    assert half_words("4.2", "hi-IN") is None
    assert half_words("0.5", "hi-IN") is None
    assert half_words("4", "hi-IN") is None
    assert forms("quantity", "4.5", "en-IN", after=" hours.")[0].text == "four and a half"
    assert forms("quantity", "4.5", "en-IN", after=" percent.")[0].text == "four point five"
    assert forms("time", "15:30", "en-IN")[0].text == "three thirty in the afternoon"
    assert forms("amount", "1500", "hi-IN")[0].text == "एक हज़ार पाँच सौ रुपये"
    assert all(h.needs_native_review for h in HALVES.values())


@pytest.mark.parametrize("language, value, want", [
    ("hi-IN", "15:15", "दोपहर सवा तीन बजे"), ("hi-IN", "15:30", "दोपहर साढ़े तीन बजे"),
    ("hi-IN", "13:30", "दोपहर डेढ़ बजे"), ("hi-IN", "02:30", "रात ढाई बजे"),
    ("hi-IN", "15:45", "दोपहर पौने चार बजे"), ("hi-IN", "15:20", "दोपहर तीन बजकर बीस मिनट"),
    ("mr-IN", "14:30", "दुपारी अडीच वाजता"), ("gu-IN", "08:15", "સવારે સવા આઠ વાગ્યે"),
    ("gu-IN", "12:45", "બપોરે પોણા એક વાગ્યે"),
])  # fmt: skip
def test_clock_times(language, value, want):
    text = forms("time", value, language)[0].text
    assert text == want
    assert match("time", value, text, language, strict=True).found


@pytest.mark.parametrize("language, want", [
    ("hi-IN", "चार हज़ार पाँच सौ पैंसठ रुपये, पचास पैसे"), ("mr-IN", "चार हजार पाचशे पासष्ट रुपये, पन्नास पैसे"),
    ("gu-IN", "ચાર હજાર પાંચસો પાંસઠ રૂપિયા, પચાસ પૈસા"),
    ("en-IN", "four thousand five hundred and sixty five rupees, and fifty paise"),
])  # fmt: skip
def test_a_break_between_rupees_and_paise(language, want):
    first = forms("amount", "4565.50", language)[0]
    assert first.text == want
    assert [first.text[a:b] for a, b in first.groups] == want.split(", ")


@pytest.mark.parametrize("language", LANGS)
def test_every_form_still_says_the_value(language):
    """Read back by the frozen matcher. It has no words for "four and a half", so English skips that one."""
    rng = random.Random(11)
    for _ in range(150):
        amount = f"{rng.randint(1, 9_999_999)}.{rng.randint(1, 99):02d}"
        phone = "9" + "".join(rng.choice("0123456789") for _ in range(9))
        code = "".join(rng.choice("BKMR") for _ in range(3)) + str(rng.randint(10_000, 99_999))
        for kind, value in (("amount", amount), ("phone", phone), ("code", code),
                            ("time", f"{rng.randint(0, 23):02d}:{rng.choice((0, 15, 30, 45, 52)):02d}")):
            for f in forms(kind, value, language):
                heard = " ".join(f.text.split())  # a recogniser writes no line breaks
                assert match(kind, value, heard, language).found, (kind, value, f.text)
                assert all(f.text[a:b].strip() for a, b in f.groups)


def test_the_two_breaks_differ():
    assert GAP != INNER
    assert GAP.split() == INNER.split() == [","]
