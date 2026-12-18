import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import voice_ai.contracts.models as m


def test_schemas_are_current():
    out = Path(m.__file__).parent / "schemas"
    for c in m.EXPORTED:
        assert json.loads((out / f"{c.__name__}.json").read_text()) == c.model_json_schema(), (
            "run: uv run python scripts/export_schemas.py"
        )


def test_span_order_is_enforced():
    with pytest.raises(ValidationError):
        m.WordSpan(text="क", char_start=0, char_end=1, start=1.0, end=0.5)


def test_syllable_must_point_at_a_word():
    s = m.SyllableSpan(akshara="क", word_index=0, start=0, end=1, nucleus_start=0, nucleus_end=1)
    with pytest.raises(ValidationError):
        m.Timing(words=[], syllables=[s], source="t")


def test_test_item_uses_register_key():
    t = m.TestItem.model_validate(
        dict(id="a", language="hi-IN", register="list", punctuated="क।", unpunctuated="क")
    )
    assert t.model_dump(by_alias=True)["register"] == "list"
