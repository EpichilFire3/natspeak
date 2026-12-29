"""Tests for the benchmark set. The parser here is deliberately independent of the kit's entity code."""

import itertools
import re
from collections import Counter

import pytest

from natspeak.bench import data
from natspeak.contracts.models import SpanKind, Utterance

LANGUAGES = ["hi-IN", "mr-IN", "gu-IN", "en-IN"]

MONTHS = {
    "hi-IN": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर",
    "mr-IN": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर",
    "gu-IN": "જાન્યુઆરી ફેબ્રુઆરી માર્ચ એપ્રિલ મે જૂન જુલાઈ ઑગસ્ટ સપ્ટેમ્બર ઑક્ટોબર નવેમ્બર ડિસેમ્બર",
    "en-IN": "January February March April May June July August September October November December",
}
SCALES = {"लाख": 10**5, "લાખ": 10**5, "lakh": 10**5, "करोड़": 10**7, "कोटी": 10**7, "કરોડ": 10**7,
          "crore": 10**7}
# day part -> which half of the day a 12-hour clock number falls in
DAYPARTS = {
    "सुबह": "am", "सकाळी": "am", "સવારે": "am",
    "दोपहर": "noon", "दुपारी": "noon", "બપોરે": "noon",
    "शाम": "pm", "संध्याकाळी": "pm", "સાંજે": "pm",
    "रात": "night", "रात्री": "night", "રાત્રે": "night",
}

FORMATS = {
    "amount": r"(0|[1-9][0-9]*)(\.[0-9]{2})?",
    "date": r"(0000|[0-9]{4})-(0[1-9]|1[0-2])-(0[0-9]|[12][0-9]|3[01])",
    "time": r"([01][0-9]|2[0-3]):[0-5][0-9]",
    "phone": r"[0-9]{8,13}",
    "code": r"[A-Z0-9]+",
    "quantity": r"[0-9]+(\.[0-9]+)?",
    "name": r"[^0-9₹]+",
    "address": r".+",
}


def parse_amount(s):
    m = re.fullmatch(r"₹([0-9,]+)(?:\.([0-9]+))?(?: (\S+))?", s)
    whole, frac, unit = m.groups()
    if "," in whole:  # Indian grouping only
        assert re.fullmatch(r"[0-9]{1,2}(,[0-9]{2})*,[0-9]{3}", whole), s
    whole = int(whole.replace(",", ""))
    if unit:
        scale = SCALES[unit]
        return str(whole * scale + (int(frac) * scale // 10 ** len(frac) if frac else 0))
    assert frac is None or len(frac) == 2, s
    return f"{whole}.{frac}" if frac else str(whole)


def parse_date(s, language):
    if m := re.fullmatch(r"([0-9]{2})/([0-9]{2})/([0-9]{4})", s):
        return f"{m[3]}-{m[2]}-{m[1]}"
    months = MONTHS[language].split()
    words = s.split()
    day = 0
    if words[0].isdigit() and len(words[0]) <= 2:
        day = int(words.pop(0))
    month = months.index(words.pop(0)) + 1
    year = words.pop(0) if words else "0000"
    assert not words, s
    return f"{year}-{month:02d}-{day:02d}"


def parse_time(s):
    if m := re.fullmatch(r"([0-9]{1,2}):([0-9]{2}) (AM|PM)", s):
        hour = int(m[1]) % 12 + (12 if m[3] == "PM" else 0)
        return f"{hour:02d}:{m[2]}"
    m = re.fullmatch(r"(\S+) ([0-9]{1,2})(?::([0-9]{2}))? (बजे|वाजता|વાગ્યે)", s)
    part, clock, minute = DAYPARTS[m[1]], int(m[2]), m[3] or "00"
    assert 1 <= clock <= 12, s
    if part == "am":
        hour = clock % 12
    elif part == "noon":
        hour = clock % 12 + 12
    elif part == "pm":
        hour = clock + 12
    else:  # night: 8-11 are before midnight, 12 and 1-3 after it
        hour = clock + 12 if 7 <= clock <= 11 else clock % 12
    return f"{hour:02d}:{minute}"


def parse(kind, surface, language):
    if kind == "amount":
        return parse_amount(surface)
    if kind == "date":
        return parse_date(surface, language)
    if kind == "time":
        return parse_time(surface)
    if kind == "phone":
        assert re.fullmatch(r"[0-9]+( [0-9]+)*", surface), surface
        return surface.replace(" ", "")
    if kind == "code":
        assert re.fullmatch(r"[A-Z0-9]+([ -][A-Z0-9]+)*", surface), surface
        return re.sub(r"[ -]", "", surface)
    return surface


def check_spans(u: Utterance):
    assert 1 <= len(u.spans) <= 3, u.id
    for s in u.spans:
        surface = u.text[s.char_start : s.char_end]
        kind = s.kind.value
        assert re.fullmatch(FORMATS[kind], s.value), (u.id, kind, s.value)
        assert parse(kind, surface, u.language) == s.value, (u.id, kind, surface, s.value)
        # the span must not cut a number or a word in half
        if s.char_start:
            assert not u.text[s.char_start - 1].isalnum(), (u.id, surface)
        if s.char_end < len(u.text):
            assert not u.text[s.char_end].isdigit(), (u.id, surface)


def test_parser_on_known_forms():
    assert parse_amount("₹1,05,205.75") == "105205.75"
    assert parse_amount("₹2.5 लाख") == "250000"
    assert parse_date("5 મે", "gu-IN") == "0000-05-05"
    assert parse_date("March", "en-IN") == "0000-03-00"
    assert parse_time("रात 12:50 बजे") == "00:50"
    assert parse_time("दुपारी 12:05 वाजता") == "12:05"
    assert parse_time("12:40 AM") == "00:40"


@pytest.mark.parametrize("language", LANGUAGES)
def test_hand_written_spans(language):
    items = data.load(language)
    assert len(items) == 30
    for u in items:
        assert type(u) is Utterance and u.language == language and u.needs_native_review
        check_spans(u)


@pytest.mark.parametrize("language", LANGUAGES)
def test_hand_written_coverage(language):
    items = data.load(language)
    kinds = Counter(s.kind for u in items for s in u.spans)
    assert all(kinds[k] >= 8 for k in SpanKind), kinds
    assert {u.scenario for u in items} == set(data.SCENARIOS)
    assert len(data.SCENARIOS) == 12
    assert len({u.text for u in items}) == 30


def test_ids_unique_and_valid():
    ids = [u.id for language in LANGUAGES for u in data.load(language)]
    assert len(set(ids)) == len(ids) == 120
    assert data.validate() == []


def test_validate_reports_problems():
    u = data.load("hi")[0]
    bad = u.model_copy(update={"spans": [u.spans[1].model_copy(update={"value": "12,450"})]})
    problems = data.validate([u, bad])
    assert any("duplicate id" in p for p in problems)
    assert any("not canonical" in p for p in problems)


def test_tags_stay_out_of_the_contract():
    items = data.load_items("mr")
    assert any(i.tags for i in items)
    assert "tags" not in data.load("mr")[0].model_dump()


@pytest.mark.parametrize("language", LANGUAGES)
def test_three_templates_per_scenario(language):
    assert set(data.TEMPLATES[language]) == set(data.SCENARIOS)
    assert all(len(set(t)) >= 3 for t in data.TEMPLATES[language].values())


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("seed", [0, 7])
def test_generated_spans(language, seed):
    items = data.generate(language, 500, seed)
    assert len(items) == 500 and len({u.id for u in items}) == 500
    for u in items:
        check_spans(u)
        assert "{" not in u.text and "}" not in u.text
    assert {u.scenario for u in items} == set(data.SCENARIOS)
    assert {s.kind for u in items for s in u.spans} == set(SpanKind)
    assert data.validate(items) == []


def test_generator_is_deterministic():
    a = data.generate("gu-IN", 100, 3)
    assert a == data.generate("gu", 100, 3)
    assert a != data.generate("gu-IN", 100, 4)
    assert a[:40] == data.generate("gu-IN", 40, 3)


def test_generator_scenario_filter():
    items = data.generate("en-IN", 9, 1, scenarios=["otp", "emi_due"])
    assert [u.scenario for u in items[:4]] == ["otp", "emi_due", "otp", "emi_due"]
    with pytest.raises(ValueError):
        data.generate("en-IN", 1, 1, scenarios=["weather"])
    with pytest.raises(ValueError):
        data.generate("ta-IN", 1, 1)


def test_stats_cli(capsys):
    assert data.main(["--stats"]) == 0
    out = capsys.readouterr().out
    assert "hi-IN: 30 utterances" in out and "0 problems" in out


# --- regressions from review -----------------------------------------------------------------------


def shapes(utterances):
    """What a line asks of the listener, independent of its language."""
    return [(u.scenario, tuple(s.kind.value for s in u.spans)) for u in utterances]


PAIRS = list(itertools.combinations(LANGUAGES, 2))


@pytest.mark.parametrize("a,b", PAIRS)
def test_hand_written_sets_are_not_parallel(a, b):
    left, right = shapes(data.load(a)), shapes(data.load(b))
    assert sum(x == y for x, y in zip(left, right, strict=True)) <= 8, "line-for-line parallel"
    assert sum((Counter(left) & Counter(right)).values()) <= 18, "same situations in another order"


@pytest.mark.parametrize("a,b", PAIRS)
def test_templates_are_not_parallel(a, b):
    def template_shapes(language):
        return Counter(
            (scenario, tuple(re.findall(r"\{(\w+)", t)))
            for scenario, templates in data.TEMPLATES[language].items()
            for t in templates
        )

    assert sum((template_shapes(a) & template_shapes(b)).values()) <= 18


def test_hindi_generator_never_makes_a_person_the_subject():
    # a gendered verb cannot agree with a randomly drawn name, so a name is only addressed or governed
    for u in data.generate("hi", 500, 42):
        for s in u.spans:
            if s.kind.value == "name":
                rest = u.text[s.char_end :]
                assert re.match(r"( जी| के | की | है|[,।?])", rest), u.text


@pytest.mark.parametrize("language", ["mr-IN", "gu-IN"])
def test_postpositions_join_words(language):
    split = re.compile(
        rf"(?:{'|'.join(MONTHS[language].split() + list(SCALES))}) (?:च्या|पर्यंत|ना|નો|ની|નું|એ|માં)(?=[ ,.?]|$)"
    )
    for u in data.load(language) + data.generate(language, 500, 42):
        assert not split.search(u.text), u.text


def test_no_line_asks_the_listener_to_read_a_code_out():
    ask = re.compile(r"share the code|कोड [A-Z0-9]+ बताइए|हा कोड सांगा|કોડ [A-Z0-9]+ જણાવો")
    for language in LANGUAGES:
        for u in data.load(language) + data.generate(language, 500, 42):
            assert not ask.search(u.text), u.text


@pytest.mark.parametrize(
    "kind,value",
    [("amount", "99"), ("date", "2027-02-31"), ("date", "2027-02-07"), ("time", "03:00"),
     ("phone", "9999999999"), ("code", "ZZ9"), ("quantity", "999")],
)
def test_validate_compares_values_with_the_text(kind, value):
    for language in LANGUAGES:
        u = next(u for u in data.load(language) if any(s.kind.value == kind for s in u.spans))
        spans = [s.model_copy(update={"value": value}) if s.kind.value == kind else s for s in u.spans]
        assert data.validate([u.model_copy(update={"spans": spans})]), (u.id, kind, value)
