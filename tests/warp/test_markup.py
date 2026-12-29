import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from natspeak.contracts import TagKind
from natspeak.warp.markup import MarkupError, parse, render


def spans(doc):
    return [(t.kind.value, doc.plain_text[t.char_start : t.char_end], t.value) for t in doc.tags]


def test_plain_text_is_untouched():
    text = "आज  मौसम 24/7 अच्छा है।"
    doc = parse(text)
    assert doc.plain_text == text and doc.tags == []


@pytest.mark.parametrize(
    ("text", "plain", "expected"),
    [
        ("नमस्ते [pause 600ms] दुनिया", "नमस्ते दुनिया", [("pause", "", 600.0)]),
        ("नमस्ते [pause 0.6s] दुनिया", "नमस्ते दुनिया", [("pause", "", 600.0)]),
        ("एक // दो", "एक दो", [("phrase", "", None)]),
        ("एक//दो", "एक दो", [("phrase", "", None)]),
        ("एक *दो* तीन", "एक दो तीन", [("emphasis", "दो", None)]),
        ("एक {pitch +3st} दो तीन {/pitch} चार", "एक दो तीन चार", [("pitch", "दो तीन", 3.0)]),
        ("एक {pitch -2.5st}दो{/pitch}।", "एक दो।", [("pitch", "दो", -2.5)]),
        ("{rate 0.85} एक दो {/rate}", "एक दो", [("rate", "एक दो", 0.85)]),
        ("एक [pause 300ms]।", "एक।", [("pause", "", 300.0)]),
        ("एक [pause 300ms]", "एक", [("pause", "", 300.0)]),
        ("[pause 300ms] एक", "एक", [("pause", "", 300.0)]),
        (r"5 \* 3 \[x\]", "5 * 3 [x]", []),
    ],
)
def test_strip_and_offsets(text, plain, expected):
    doc = parse(text)
    assert doc.plain_text == plain
    assert spans(doc) == expected


def test_point_tag_sits_after_previous_word():
    doc = parse("एक दो [pause 600ms] // तीन")
    assert doc.plain_text == "एक दो तीन"
    assert [t.char_start for t in doc.tags] == [5, 5]


def test_different_kinds_nest():
    doc = parse("{rate 0.9}एक {pitch +2st}*दो* तीन{/pitch}{/rate}")
    assert doc.plain_text == "एक दो तीन"
    assert spans(doc) == [("rate", "एक दो तीन", 0.9), ("emphasis", "दो", None), ("pitch", "दो तीन", 2.0)]


@pytest.mark.parametrize(
    ("text", "position"),
    [
        ("एक *दो", 3),
        ("एक * दो", 3),
        ("एक **", 3),
        ("एक {pitch +3st}दो", 3),
        ("एक {pitch +3st} {/pitch}", 3),
        ("एक {/rate}", 3),
        ("{pitch +1st}a {pitch +2st}b{/pitch}{/pitch}", 14),
        ("एक [pause abcms] दो", 10),
        ("एक [pause -5ms] दो", 10),
        ("एक [pause 0ms] दो", 10),
        ("एक [pause 99999ms] दो", 10),
        ("एक [pause 600] दो", 10),
        ("एक {rate 0}दो{/rate}", 9),
        ("एक {rate fast}दो{/rate}", 9),
        ("एक {pitch 99st}दो{/pitch}", 10),
        ("एक [pause 600ms", 3),
        ("एक [puase 600ms] दो", 3),
    ],
)
def test_errors_point_at_the_input(text, position):
    with pytest.raises(MarkupError) as err:
        parse(text)
    assert err.value.position == position


_piece = st.sampled_from(
    ["एक", "दो", "कि", "word", " ", "  ", "\n", "।", ".", "/", "\\\\", "\\*", "\\[", "\\/", "//", "*",
     "{pitch +3st}", "{pitch -1.25st}", "{/pitch}", "{rate 0.85}", "{/rate}", "[pause 600ms]",
    "[pause 0.1234s]"]
)  # fmt: skip


@settings(max_examples=1500, deadline=None)
@given(st.lists(_piece, max_size=14).map("".join))
def test_round_trip_property(text):
    try:
        doc = parse(text)
    except MarkupError as err:
        assert 0 <= err.position < len(text)
        return
    for t in doc.tags:
        assert 0 <= t.char_start <= t.char_end <= len(doc.plain_text)
        if t.kind in (TagKind.pause, TagKind.phrase):
            assert t.char_start == t.char_end
        else:
            span = doc.plain_text[t.char_start : t.char_end]
            assert span and span == span.strip()
    assert parse(render(doc)) == doc


@given(st.text(alphabet="aक/*[]{}\\ .", max_size=12))
def test_any_plain_text_can_be_escaped(text):
    from natspeak.contracts import MarkupDoc

    doc = MarkupDoc(plain_text=text)
    assert parse(render(doc)) == doc


@pytest.mark.parametrize("text", ["एक{pitch +3st}{rate 0.85} ।{/pitch}{/rate}", "एक[pause 600ms] ।"])
def test_space_between_a_tag_and_closing_punctuation_is_dropped(text):
    doc = parse(text)
    assert doc.plain_text == "एक।"
    assert parse(render(doc)) == doc
