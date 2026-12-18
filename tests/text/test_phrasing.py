import pytest

from voice_ai.text.phrasing import suggest_phrases
from voice_ai.text.testset import load_testset


@pytest.mark.parametrize(
    "text,language,want",
    [
        ("मैं कल घर गया लेकिन वह वहाँ नहीं था", "hi-IN", "मैं कल घर गया // लेकिन वह वहाँ नहीं था"),
        ("मी काल घरी गेलो पण तो तिथे नव्हता", "mr-IN", "मी काल घरी गेलो // पण तो तिथे नव्हता"),
        ("राम और श्याम घर गए", "hi-IN", "राम और श्याम घर गए"),
        ("मैं कल घर गया, लेकिन वह वहाँ नहीं था", "hi-IN", "मैं कल घर गया, लेकिन वह वहाँ नहीं था"),
        ("", "hi-IN", ""),
    ],
)
def test_suggest(text, language, want):
    assert suggest_phrases(text, language) == want


def test_text_is_kept_and_second_pass_changes_nothing():
    changed = 0
    for item in load_testset():
        out = suggest_phrases(item.unpunctuated, item.language)
        assert out.replace("// ", "") == item.unpunctuated
        assert suggest_phrases(out, item.language) == out
        changed += out != item.unpunctuated
    assert changed >= 20
