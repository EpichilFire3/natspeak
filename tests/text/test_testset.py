import re
from collections import Counter

from voice_ai.text.testset import char_counts, load_testset, strip_punctuation
from voice_ai.text.tokens import tokenize_words


def test_counts_and_flags():
    items = load_testset()
    groups = Counter("hinglish" if i.hinglish else i.language for i in items)
    assert groups == {"hi-IN": 20, "mr-IN": 20, "hinglish": 5}
    sweep = [i for i in items if i.in_sweep_subset]
    assert Counter(i.language for i in sweep) == {"hi-IN": 5, "mr-IN": 5}
    assert {i.register_ for i in sweep} == {"narration", "dialogue", "question", "list"}
    assert all(i.needs_native_review for i in items)
    assert len({i.punctuated for i in items}) == 45


def test_texts():
    items = load_testset()
    for item, n in zip(items, char_counts(items).values(), strict=True):
        assert 95 <= n <= 140, (item.id, n)
        assert item.unpunctuated == strip_punctuation(item.punctuated)
        assert not re.search(r"[।,.?!;:\"-]", item.unpunctuated)
        words = [w for w, _, _ in tokenize_words(item.punctuated)]
        assert words == [w for w, _, _ in tokenize_words(item.unpunctuated)]
        assert any(re.match("[A-Za-z]", w) for w in words) == item.hinglish


def test_loads_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(load_testset()) == 45
