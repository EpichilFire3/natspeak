import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voice_ai.text.phrasing import suggest_phrases
from voice_ai.text.schwa import syllable_count, syllables
from voice_ai.text.testset import ALL_LANGUAGES, load_testset


@pytest.mark.parametrize(
    "words",
    [
        # call-centre words
        "ac|count pay|ment ba|lance de|li|ve|ry sche|dule mi|ni|mum a|mount num|ber cus|to|mer ser|vice",
        "in|su|rance trans|fer re|fund can|cel ad|dress re|ceipt con|firm par|cel ru|pees pai|se mes|sage",
        # silent e, alone and before an ending
        "file times changed called blocked used state|ments ma|nage|ment safe|ty home|work some|thing",
        # silent e inside a compound
        "nine|teen nine|teenth ware|house ware|hou|ses house|hold whole|sale whole|sa|ler base|line",
        "like|wise drive|way gate|way Lake|view here|by there|af|ter more|o|ver take|a|way safe|guard",
        # not compounds: the e is spoken
        "te|le|phone de|le|gate fe|line be|side pro|tein can|teen spe|ci|men ve|to",
        # spoken e
        "ser|vi|ces char|ges bo|xes nee|ded up|da|ted the",
        # consonant + le, re
        "ta|ble lit|tle a|vai|la|ble en|a|bled cen|tre hun|dred",
        # two vowels in a row
        "me|di|a au|di|o pe|ri|od pre|mi|um so|ci|e|ty re|a|li|ty port|fo|li|o",
        "co|o|pe|rate co|or|di|nate Coo|per cli|ent cre|a|ted re|ac|tion ac|tu|al go|ing vi|de|o",
        # one vowel sound
        "ac|tion of|fi|cial pa|tient cau|tious mar|riage crea|ture re|view",
        # u and y as consonants
        "ques|tion guest queue cheque league yes pla|yer em|plo|yee",
        # exceptions, with capitals and endings kept
        "Wednes|day busi|ness Peo|ple's a|re|as i|de|a eve|ry|thing a|ny|one law|yers di|a|be|tes",
        # contractions
        "don't di|dn't is|n't you've it's it|'ll that|'ll you'll",
    ],
)
def test_syllable_seeds(words):
    for w in words.split():
        got = syllables(w.replace("|", ""), "en-IN")
        assert len(got) == w.count("|") + 1, (w, got)


ONES = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 2, 8: 1, 9: 1, 10: 1, 11: 3, 12: 1, 13: 2, 14: 2, 15: 2, 16: 2,
        17: 3, 18: 2, 19: 2}  # fmt: skip
TENS = {20: 2, 30: 2, 40: 2, 50: 2, 60: 2, 70: 3, 80: 2, 90: 2}


@pytest.mark.parametrize("n", range(1, 100))
def test_every_number_to_99(n):
    want = ONES[n] if n < 20 else TENS[n - n % 10] + ONES.get(n % 10, 0)
    assert syllable_count(str(n), "en-IN") == want


@pytest.mark.parametrize(
    "word,parts",
    [
        ("account", ["ac", "count"]),
        ("payment", ["pay", "ment"]),
        ("schedule", ["sche", "dule"]),
        ("statement", ["state", "ment"]),
        ("little", ["lit", "tle"]),
        ("checking", ["check", "ing"]),
        ("exit", ["ex", "it"]),
        ("AREA", ["A", "RE", "A"]),
        ("Area", ["A", "re", "a"]),
        ("OTP", ["O", "T", "P"]),
        ("OTPs", ["O", "T", "Ps"]),
        ("PIN", ["PIN"]),
        ("PLEASE", ["PLEASE"]),
        ("didn\u2019t", ["di", "dn\u2019t"]),
        ("pls", ["pls"]),
    ],
)
def test_parts(word, parts):
    assert syllables(word, "en-IN") == parts


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyzAEIOUYTSé'’", min_size=1, max_size=14))
def test_join_back_and_never_empty(word):
    parts = syllables(word, "en-IN")
    assert parts and all(parts)
    if re.match("[A-Za-z]", word):
        assert "".join(parts) == word


@pytest.mark.parametrize("language", ["hi-IN", "gu-IN"])
def test_latin_words_read_the_same_in_every_language(language):
    for w in ("payment", "OTP", "Wednesday"):
        assert syllable_count(w, language) == syllable_count(w, "en-IN")


@pytest.mark.parametrize(
    "text,want",
    [
        ("we called you twice but nobody picked up", "we called you twice // but nobody picked up"),
        ("please call us back if the parcel is late", "please call us back // if the parcel is late"),
        ("salt and rice are in the bag", "salt and rice are in the bag"),
        ("we called you twice, but nobody picked up", "we called you twice, but nobody picked up"),
    ],
)
def test_phrase_breaks(text, want):
    assert suggest_phrases(text, "en-IN") == want


@pytest.mark.parametrize("number", (1, 6, 13))
def test_synthetic_voice_and_segmenter(tmp_path, number):
    from voice_ai.contracts import SynthRequest
    from voice_ai.providers.synthetic import SyntheticProvider
    from voice_ai.quality.accuracy import alignment_error
    from voice_ai.timing.aligners import get_aligner

    text = next(i for i in load_testset(languages=ALL_LANGUAGES) if i.id == f"en-{number:02d}").punctuated
    req = SynthRequest(provider="synthetic", model="synthetic-v1", text=text, language="en-IN")
    res = SyntheticProvider(out_dir=tmp_path).synth(req)
    timing = get_aligner("segmenter").align(res.audio_path, text, "en-IN")
    assert alignment_error(timing, res.provider_timing)["median_ms"] <= 20
