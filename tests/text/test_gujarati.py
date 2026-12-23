import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voice_ai.text.akshara import parse_aksharas, split_aksharas, to_devanagari
from voice_ai.text.phrasing import suggest_phrases
from voice_ai.text.schwa import _rules, syllable_count, syllables
from voice_ai.text.testset import ALL_LANGUAGES, load_testset
from voice_ai.text.tokens import is_number, script_of, tokenize_words

GUJR = st.text(alphabet=[chr(c) for c in range(0xA80, 0xB00)] + ["\u200c", "\u200d"], min_size=1, max_size=12)


@pytest.mark.parametrize(
    "word,parts",
    [
        ("કમળ", ["ક", "મ", "ળ"]),
        ("મિત્ર", ["મિ", "ત્ર"]),
        ("સ્ત્રી", ["સ્ત્રી"]),
        ("પાંચ", ["પાં", "ચ"]),
        ("હિંદી", ["હિં", "દી"]),
        ("ચાઁદ", ["ચાઁ", "દ"]),
        ("દુઃખ", ["દુઃ", "ખ"]),
        ("ફ઼ન", ["ફ઼", "ન"]),
        ("આઈ", ["આ", "ઈ"]),
        ("ઑફિસ", ["ઑ", "ફિ", "સ"]),
        ("અર્થાત્", ["અ", "ર્થા", "ત્"]),
        ("જ્ઞાન", ["જ્ઞા", "ન"]),
    ],
)
def test_aksharas(word, parts):
    assert split_aksharas(word) == parts


def test_akshara_fields_match_the_devanagari_twin():
    a, b = parse_aksharas("ક્ષિં"), parse_aksharas("क्षिं")
    assert a[0].text == "ક્ષિં" and a[0].consonants == b[0].consonants == ("क", "ष")
    assert (a[0].matra, a[0].modified, a[0].inherent) == ("ि", True, False)


@given(GUJR | st.text(max_size=10))
def test_aksharas_join_back_and_fold_keeps_length(word):
    assert "".join(split_aksharas(word)) == word
    assert len(to_devanagari(word)) == len(word)


@given(GUJR)
def test_syllables_never_empty_and_join_back(word):
    parts = syllables(word, "gu-IN")
    assert parts and all(parts)
    if not is_number(word):
        assert "".join(parts) == word


@pytest.mark.parametrize(
    "word",
    [
        # word-final schwa
        "ઘર", "ત્રણ", "દોસ્ત", "થાય", "ખ|બર", "સ|વાર", "ખે|તર",
        "મિ|ત્ર", "પ્રિ|ય", "ન",
        # medial schwa
        "કર|વું", "રમ|તું", "બોલ|વું", "સાં|ભળ|વું", "સ|મજ|વું", "દીક|રી", "છોક|રો", "વાદ|ળો", "ર|મક|ડું",
        "સર|કાર", "વર|સાદ", "સોમ|વાર", "મં|ગળ|વાર", "અમ|દા|વાદ", "રાજ|કોટ", "આપ|ણે", "તમ|ને",
        # kept: after a cluster, before a vowel, nasalised
        "પ|રં|તુ", "જ|ઈ|એ", "પુ|સ્તક",
        # case endings, alone and stacked, on a noun that ends in a cluster or is an exception
        "ઘર|માં", "ઘર|માં|થી", "બેંક|નો", "મિ|ત્ર|ને", "ભાવ|ન|ગર", "ભાવ|ન|ગર|માં|થી",
        # place names in -નગર, not listed one by one, and names that are
        "મ|ણિ|ન|ગર", "રામ|ન|ગર", "વિ|દ્યા|ન|ગર|માં", "ગાં|ધી|ન|ગર", "સુ|રે|ન્દ્ર|ન|ગર", "ન|ગર", "ન|ગર|માં",
        "ન|ગર|પા|લિ|કા", "મ|હા|ન|ગર|પા|લિ|કા|ની", "ગણ|પ|તિ", "સા|બર|મ|તી",
        # words that only look like noun + ending
        "મ|ને", "અ|ને", "ન|થી", "પ|ત્ની",
    ],
)  # fmt: skip
def test_syllable_seeds(word):
    assert "|".join(syllables(word.replace("|", ""), "gu-IN")) == word


NUMBER_WORDS = {
    19: "ઓગ|ણીસ", 21: "એક|વીસ", 29: "ઓ|ગણ|ત્રીસ", 31: "એક|ત્રીસ", 32: "બ|ત્રીસ", 35: "પાં|ત્રીસ", 37: "સાડ|ત્રીસ",
    38: "આડ|ત્રીસ", 39: "ઓ|ગણ|ચા|લીસ", 41: "એક|તા|લીસ", 47: "સુડ|તા|લીસ", 48: "અડ|તા|લીસ", 49: "ઓ|ગણ|પ|ચાસ",
    50: "પ|ચાસ", 59: "ઓ|ગણ|સાઠ", 61: "એક|સઠ", 67: "સડ|સઠ", 69: "અગ|ણો|સિ|ત્તેર", 79: "ઓગ|ણા|એં|સી",
}  # fmt: skip


@pytest.mark.parametrize("n,word", NUMBER_WORDS.items())
def test_number_words(n, word):
    """The words with a schwa inside; the prefix ઓગણ- splits one way before every consonant."""
    assert "|".join(syllables(word.replace("|", ""), "gu-IN")) == word
    assert "|".join(syllables(str(n), "gu-IN")) == word


def test_exceptions_join_back():
    for language, words in _rules()["exceptions"].items():
        for word, parts in words.items():
            assert "".join(parts) == word, (language, word)


def test_digits_and_script():
    assert is_number("૨૫") and is_number("२५") and is_number("₹૫૦૦")
    assert syllables("૨૫", "gu-IN") == syllables("25", "gu-IN")
    got = [script_of(w) for w in ("घर", "ઘર", "ghar", "É", "૨૫", "२५", "₹500", "10:30", "?", "", "தமிழ்")]
    assert got == ["devanagari", "gujarati", "latin", "latin"] + ["number"] * 4 + ["other"] * 3


def test_tokens():
    text = '"હા," રીટાએ કહ્યું, "૧૫/૦૮/૨૦૨૬ ના રોજ ₹૧,૫૦૦ office માં ધીમે-ધીમે આપો।" ૧૦:૩૦'
    toks = tokenize_words(text)
    assert all(text[a:b] == w for w, a, b in toks)
    assert [w for w, _, _ in toks] == (
        "હા રીટાએ કહ્યું ૧૫/૦૮/૨૦૨૬ ના રોજ ₹૧,૫૦૦ office માં ધીમે ધીમે આપો ૧૦:૩૦".split()
    )


@pytest.mark.parametrize(
    "text,want",
    [
        ("હું ગઈકાલે ઘરે ગયો અને તે ત્યાં નહોતો", "હું ગઈકાલે ઘરે ગયો // અને તે ત્યાં નહોતો"),
        ("તે ઘરે આવ્યો હતો પણ હું બહાર હતો", "તે ઘરે આવ્યો હતો // પણ હું બહાર હતો"),
        ("આજે સાંજે ઘરે હું પણ તારી સાથે આવીશ", "આજે સાંજે ઘરે હું પણ તારી સાથે આવીશ"),  # "I too"
        ("આજે બિલની રકમ ભરજો નહીં તો દંડ લાગશે", "આજે બિલની રકમ ભરજો નહીં તો દંડ લાગશે"),  # "otherwise"
        ("રીટા અને મીના ઘરે ગયાં", "રીટા અને મીના ઘરે ગયાં"),
        ("હું આવીશ નહીં કારણકે મારી તબિયત સારી નથી", "હું આવીશ નહીં // કારણકે મારી તબિયત સારી નથી"),
        ("હું આવીશ નહીં કારણ કે મારી તબિયત સારી નથી", "હું આવીશ નહીં // કારણ કે મારી તબિયત સારી નથી"),
    ],
)
def test_phrase_breaks(text, want):
    assert suggest_phrases(text, "gu-IN") == want


def test_test_set_items_are_gujarati_only():
    items = [i for i in load_testset(languages=ALL_LANGUAGES) if i.language == "gu-IN"]
    assert len(items) == 20
    for i in items:
        assert {script_of(w) for w, _, _ in tokenize_words(i.punctuated)} == {"gujarati"}
        assert not re.search("[\u0900-\u0963]", i.punctuated)
        assert all(syllable_count(w, "gu-IN") for w, _, _ in tokenize_words(i.punctuated))


@pytest.mark.parametrize("number", (1, 9, 13))
def test_synthetic_voice_and_segmenter(tmp_path, number):
    from voice_ai.contracts import SynthRequest
    from voice_ai.providers.synthetic import SyntheticProvider
    from voice_ai.quality.accuracy import alignment_error
    from voice_ai.timing.aligners import get_aligner

    text = next(i for i in load_testset(languages=ALL_LANGUAGES) if i.id == f"gu-{number:02d}").punctuated
    req = SynthRequest(provider="synthetic", model="synthetic-v1", text=text, language="gu-IN")
    res = SyntheticProvider(out_dir=tmp_path).synth(req)
    timing = get_aligner("segmenter").align(res.audio_path, text, "gu-IN")
    assert alignment_error(timing, res.provider_timing)["median_ms"] <= 20
