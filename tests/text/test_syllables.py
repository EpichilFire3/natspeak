from functools import partial

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voice_ai.text.akshara import split_aksharas
from voice_ai.text.normalize import HI, MR, normalize, number_to_words
from voice_ai.text.schwa import syllable_count, syllables
from voice_ai.text.tokens import tokenize_words

# The cases of this file are style v1, which the stored benchmark runs were made in.
normalize = partial(normalize, style="v1")
DEVA = st.text(alphabet=[chr(c) for c in range(0x900, 0x980)] + ["\u200c", "\u200d"], min_size=1, max_size=12)


@pytest.mark.parametrize(
    "word,parts",
    [
        ("कमल", ["क", "म", "ल"]),
        ("मित्र", ["मि", "त्र"]),
        ("स्त्री", ["स्त्री"]),
        ("हिंदी", ["हिं", "दी"]),
        ("पाँच", ["पाँ", "च"]),
        ("दुःख", ["दुः", "ख"]),
        ("लड़का", ["ल", "ड़", "का"]),
        ("आई", ["आ", "ई"]),
        ("अर्थात्", ["अ", "र्था", "त्"]),
        ("दुसऱ्या", ["दु", "स", "ऱ्या"]),
        ("ऑफिस", ["ऑ", "फि", "स"]),
    ],
)
def test_aksharas(word, parts):
    assert split_aksharas(word) == parts


@given(DEVA | st.text(max_size=10))
def test_aksharas_join_back(word):
    assert "".join(split_aksharas(word)) == word


@given(DEVA, st.sampled_from(["hi-IN", "mr-IN"]))
def test_syllables_never_empty_and_join_back(word, language):
    parts = syllables(word, language)
    assert parts and all(parts)
    if not any(c.isdigit() for c in word):
        assert "".join(parts) == word


@pytest.mark.parametrize(
    "word,n",
    [
        ("कमल", 2),
        ("किताब", 2),
        ("रखना", 2),
        ("घर", 1),
        ("सड़क", 2),
        ("लड़का", 2),
        ("समझना", 3),
        ("नमक", 2),
        ("मतलब", 2),
        ("मित्र", 2),
        ("दोस्त", 1),
        ("न", 1),
        ("सरकार", 2),
        ("नागरिक", 2),
        ("लखनऊ", 3),
        ("प्रदर्शन", 3),
        ("चमत्कार", 3),
        ("सफलता", 3),
        ("कृपया", 3),
        ("बचपन", 2),
        ("देखकर", 2),
        ("यह", 1),
        ("पूर्व", 1),
        ("प्रिय", 2),
        ("स्वतंत्रता", 4),
        ("इसलिए", 3),
        ("वक्त", 1),
        ("जंगल", 2),
    ],
)
def test_hindi_counts(word, n):
    assert syllable_count(word, "hi-IN") == n


@pytest.mark.parametrize("word,n", [("घर", 1), ("पाऊस", 2), ("शब्द", 2), ("मित्र", 2), ("आहे", 2), ("पुस्तक", 2)])
def test_marathi_counts(word, n):
    assert syllable_count(word, "mr-IN") == n


def test_number_and_latin_counts():
    assert syllables("25", "hi-IN") == syllables("पच्चीस", "hi-IN")
    assert syllable_count("२५", "mr-IN") == syllable_count("पंचवीस", "mr-IN")
    assert syllable_count("meeting", "hi-IN") == 2
    assert syllable_count("file", "hi-IN") == 1
    assert syllable_count("TTS", "hi-IN") == 3


def test_tokens_offsets():
    text = 'डॉ. राव ने कहा, "धीरे-धीरे" 25% काम ₹1,500 में! It\'s ok। १५/०८/१९४७ 10:30'
    toks = tokenize_words(text)
    assert all(text[a:b] == w for w, a, b in toks)
    assert [w for w, _, _ in toks] == [
        "डॉ",
        "राव",
        "ने",
        "कहा",
        "धीरे",
        "धीरे",
        "25%",
        "काम",
        "₹1,500",
        "में",
        "It's",
        "ok",
        "१५/०८/१९४७",
        "10:30",
    ]


@given(st.text(alphabet="कमा ्।,?ab' 1२%₹.:/-\n", max_size=30))
def test_token_offsets_property(text):
    toks = tokenize_words(text)
    assert all(text[a:b] == w and w.strip() == w for w, a, b in toks)
    assert all(x[2] <= y[1] for x, y in zip(toks, toks[1:], strict=False))


def test_number_tables_complete():
    for table in (HI, MR):
        assert len(table) == 100 and len(set(table)) == 100


@pytest.mark.parametrize(
    "text,language,want",
    [
        ("25", "hi-IN", "पच्चीस"),
        ("105", "hi-IN", "एक सौ पाँच"),
        ("9999", "hi-IN", "नौ हज़ार नौ सौ निन्यानवे"),
        ("1947", "hi-IN", "उन्नीस सौ सैंतालीस"),
        ("2024", "hi-IN", "दो हज़ार चौबीस"),
        ("100", "mr-IN", "शंभर"),
        ("125", "mr-IN", "एकशे पंचवीस"),
        ("1960", "mr-IN", "एकोणीसशे साठ"),
        ("१५/०८/१९४७", "hi-IN", "पंद्रह अगस्त उन्नीस सौ सैंतालीस"),
        ("₹1,500", "hi-IN", "एक हज़ार पाँच सौ रुपये"),
        ("25%", "mr-IN", "पंचवीस टक्के"),
        ("3.5", "hi-IN", "तीन दशमलव पाँच"),
        ("10:30", "hi-IN", "दस बजकर तीस मिनट"),
        ("डॉ. राव", "mr-IN", "डॉक्टर राव"),
        ("5 कि.मी. दूर", "hi-IN", "पाँच किलोमीटर दूर"),
    ],
)
def test_normalize(text, language, want):
    assert normalize(text, language).text == want


def test_all_numbers_expand():
    for lang in ("hi-IN", "mr-IN"):
        seen = {number_to_words(n, lang) for n in range(10000)}
        assert len(seen) == 10000


def test_latin_kept_and_listed():
    r = normalize("आज meeting 5 बजे है", "hi-IN")
    assert r.text == "आज meeting पाँच बजे है" and r.latin_words == ["meeting"]


@pytest.mark.parametrize(
    "text,language,want",
    [
        ("10:00 बजे", "hi-IN", "दस बजे"),
        ("सुबह 10:30 बजे चलो", "hi-IN", "सुबह दस बजकर तीस मिनट चलो"),
        ("10:00 वाजता", "mr-IN", "दहा वाजता"),
        ("10:30 वाजता", "mr-IN", "दहा वाजून तीस मिनिटे"),
        ("₹50 करोड़", "hi-IN", "पचास करोड़ रुपये"),
        ("₹50 करोड़ रुपये", "hi-IN", "पचास करोड़ रुपये"),
        ("₹500 रुपये", "hi-IN", "पाँच सौ रुपये"),
        ("₹5 हज़ार", "hi-IN", "पाँच हज़ार रुपये"),
        ("₹5 लाख", "mr-IN", "पाच लाख रुपये"),
        ("₹5 कोटी", "mr-IN", "पाच कोटी रुपये"),
        ("₹1,100", "mr-IN", "एक हजार एकशे रुपये"),
        ("₹100", "mr-IN", "शंभर रुपये"),
        ("डॉ.शर्मा", "hi-IN", "डॉक्टर शर्मा"),
        ("डॉ. शर्मा 5 कि.मी. दूर", "hi-IN", "डॉक्टर शर्मा पाँच किलोमीटर दूर"),
        ("इ.स. 1947", "mr-IN", "इसवी सन एकोणीसशे सत्तेचाळीस"),
        ("15.08.1947", "hi-IN", "पंद्रह अगस्त उन्नीस सौ सैंतालीस"),
        ("15/8/26", "hi-IN", "पंद्रह अगस्त दो हज़ार छब्बीस"),
    ],
)
def test_units_dates_and_abbreviations(text, language, want):
    assert normalize(text, language).text == want
