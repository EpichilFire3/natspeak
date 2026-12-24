"""Every alternative spoken form says the same value: the matcher finds it in the form's own text.

500 seeded values per kind and language, drawn the way the bench's generator draws them.
"""

from __future__ import annotations

import random

import pytest

from voice_ai.adapt.targets import digit_groups
from voice_ai.bench.data import LANGUAGES, _slot
from voice_ai.contracts import SpanKind
from voice_ai.text import spoken
from voice_ai.text.entities import match

N = 500
ARGS = {
    SpanKind.amount: ("", "big"),
    SpanKind.date: ("",),
    SpanKind.time: ("",),
    SpanKind.phone: ("",),
    SpanKind.code: ("otp", "pin", "pincode", "vehicle", "ref"),
    SpanKind.quantity: ("2:90",),
}


def _values(kind: SpanKind, language: str):
    """(value, printed surface) pairs; a date may lack its year or its day."""
    rng = random.Random(f"{kind}:{language}")
    for i in range(N):
        surface, value = _slot(rng, language, kind, ARGS[kind][i % len(ARGS[kind])])
        if kind is SpanKind.time:
            value = f"{rng.randrange(24):02d}:{rng.randrange(60):02d}" if i % 2 else value
        if kind is SpanKind.date and i % 10 == 9:
            value = value[:8] + "00"
        yield value, surface


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("kind", list(ARGS))
def test_every_alternative_says_the_value(kind, language):
    wrong = []
    for value, surface in _values(kind, language):
        groups = digit_groups(kind, value, surface) if kind in (SpanKind.phone, SpanKind.code) else None
        forms = spoken.variants(kind, value, language, groups)
        assert forms and len({t for t, _ in forms}) == len(forms)
        assert all(sum(g) == len(value) for _, g in forms if g)
        heard = [match(kind, value, t, language).found for t, _ in forms]
        wrong += [(value, forms[i][0]) for i, found in enumerate(heard) if not found]
    assert not wrong, f"{len(wrong)} forms lose the value, e.g. {wrong[:5]}"


@pytest.mark.parametrize("language", LANGUAGES)
def test_alternatives_carry_no_figures_a_vendor_misreads(language):
    for kind in ARGS:
        for value, _ in _values(kind, language):
            for text, _groups in spoken.variants(kind, value, language):
                assert not any(x in text for x in ("₹", "/", ":", "Rs")), text
                longest = max((len(w) for w in text.split() if w.strip(",").isdigit()), default=0)
                assert longest <= 4, text  # a year in figures is the longest number left


def test_order_and_styles():
    assert [t for t, _ in spoken.variants("time", "18:30", "en-IN")] == [
        "six thirty in the evening", "half past six in the evening", "six thirty PM",
    ]  # fmt: skip
    phone = spoken.variants("phone", "9876543210", "en-IN", [3, 3, 4])
    assert [g for _, g in phone] == [[3, 3, 4], [5, 5], [3, 3, 4]][: len(phone)]
    assert spoken.say("phone", "9988000112", "en-IN", groups=[5, 5], doubles=True) == (
        "double nine double eight zero, double zero double one two"
    )
    english = spoken.variants("phone", "9876543210", "hi-IN", [3, 3, 4])[2][0]
    assert english == "nine eight seven, six five four, three two one zero"
    assert spoken.say("date", "2027-01-09", "hi-IN", style="figures") == "9 जनवरी 2027"
    assert spoken.say("amount", "8975.50", "hi-IN", style="separated") == (
        "आठ हज़ार, नौ सौ पचहत्तर रुपये, पचास पैसे"
    )
    assert [t for t, _ in spoken.variants("name", "रमा", "hi-IN")] == ["रमा"]
