import pytest

from voice_ai.contracts import SyllableSpan, Timing, WordSpan
from voice_ai.timing.textgrid import read_textgrid, write_textgrid


def sample():
    return Timing(
        words=[
            WordSpan(text="नमक", char_start=0, char_end=3, start=0.1, end=1 / 3),
            WordSpan(text='"ok"', char_start=4, char_end=8, start=1 / 3, end=0.7),
        ],
        syllables=[
            SyllableSpan(akshara="न", word_index=0, start=0.1, end=0.2, nucleus_start=0.13, nucleus_end=0.2),
            SyllableSpan(
                akshara="मक", word_index=0, start=0.2, end=1 / 3, nucleus_start=0.22, nucleus_end=0.3
            ),
            SyllableSpan(
                akshara='"ok"', word_index=1, start=1 / 3, end=0.7, nucleus_start=0.4, nucleus_end=0.5
            ),
        ],
        source="x",
    )


def test_round_trip(tmp_path):
    t = sample()
    path = tmp_path / "a.TextGrid"
    write_textgrid(t, path, 1.0)
    back = read_textgrid(path)
    assert [w.model_dump() for w in back.words] == [w.model_dump() for w in t.words]
    assert [s.model_dump() for s in back.syllables] == [s.model_dump() for s in t.syllables]


def test_praat_can_read_it(tmp_path):
    import parselmouth

    path = tmp_path / "a.TextGrid"
    write_textgrid(sample(), path, 1.0)
    grid = parselmouth.read(str(path))
    count = parselmouth.praat.call(grid, "Get number of tiers")
    assert count == 3
    assert parselmouth.praat.call(grid, "Get label of interval", 1, 2) == "नमक"
    out = tmp_path / "praat.TextGrid"
    parselmouth.praat.call(grid, "Save as text file", str(out))  # a file as Praat itself writes it
    back = read_textgrid(out)
    assert [w.text for w in back.words] == ["नमक", '"ok"']
    assert back.words[0].end == pytest.approx(1 / 3)


def test_rejects_file_without_words_and_skips_empty_interval(tmp_path):
    path = tmp_path / "b.TextGrid"
    path.write_text('File type = "ooTextFile"\n', "utf-8")
    with pytest.raises(ValueError, match="words"):
        read_textgrid(path)
    t = Timing(words=[WordSpan(text="अ", char_start=0, char_end=1, start=0.5, end=0.5)], source="x")
    with pytest.warns(UserWarning, match="no length"):
        write_textgrid(t, path, 1.0)
    assert read_textgrid(path).words == []
