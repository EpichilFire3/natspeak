"""The larger evaluation set: the same lines every time, and every value can be found in its own line."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from voice_ai.adapt.capabilities import load_capabilities
from voice_ai.adapt.models import Channel, Level, ListenerContext
from voice_ai.adapt.policy import make_plan
from voice_ai.bench.data import CANONICAL, LANGUAGES, BenchItem, load_items
from voice_ai.contracts.models import SpanKind
from voice_ai.text.entities import find_entities, match

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import build_evalset as ev  # noqa: E402

DATA = ROOT / "data/evalset"
FOUND = {"amount", "date", "time", "phone", "code", "quantity"}  # names and addresses are never "found"
# Formats `find_entities` may take for a quantity. The run does not need it: the values are marked in the
# line, and `match` scores them.
NOT_FOUND = ("phone:toll_free", "phone:landline", "code:digits", "code:last_four", "code:long")


CAPS = load_capabilities()


def lines(language: str) -> list[BenchItem]:
    text = (DATA / f"{language[:2]}.jsonl").read_text(encoding="utf-8")
    return [BenchItem.model_validate(json.loads(x)) for x in text.splitlines()]


@pytest.fixture(scope="module")
def sets() -> dict[str, list[BenchItem]]:
    return {x: lines(x) for x in LANGUAGES}


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_files_are_what_the_script_writes(language):
    written = (DATA / f"{language[:2]}.jsonl").read_text(encoding="utf-8")
    assert ev.dump(ev.build(language, ev.SIZES["middle"])) == written


def test_the_card_is_what_the_script_writes(sets):
    assert (DATA / "README.md").read_text(encoding="utf-8") == ev.card(sets, "middle", ev.SEED)


@pytest.mark.parametrize("language", LANGUAGES)
def test_another_seed_gives_other_lines_and_a_small_set_is_the_start_of_a_larger_one(language, sets):
    small = ev.build(language, ev.SIZES["small"])
    assert small == sets[language][: ev.LINES]
    other = ev.build(language, ev.SIZES["small"], seed=1)
    assert not {i.text for i in small} & {i.text for i in other}


def test_counts_per_cell(sets):
    for language, items in sets.items():
        for block in (1, 2):
            mine = [i for i in items if f"block:{block}" in i.tags]
            assert len(mine) == ev.LINES
            kinds = Counter(s.kind.value for i in mine for s in i.spans)
            assert kinds == dict.fromkeys(ev.KINDS, ev.PER_KIND), (language, block)


def test_no_line_twice_and_none_from_the_old_set(sets):
    items = [i for mine in sets.values() for i in mine]
    assert len({i.id for i in items}) == len({i.text for i in items}) == len(items) == 672
    assert not {i.text for i in items} & {i.text for x in LANGUAGES for i in load_items(x)}


def spoken(item: BenchItem) -> str:
    """The line as natural speech sends it."""
    text = make_plan(
        item.utterance(), ListenerContext(channel=Channel.phone), Level.text, CAPS, provider="sarvam",
        model="bulbul:v4-flash", voice="default", baseline_s=None, style="v3",
    ).text
    return text.replace("\n", " ")


def formats(item: BenchItem) -> list[str]:
    return [t.split(":", 1)[1] for t in item.tags if t[0].isdigit()]


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_strict_scorer_reads_every_value_as_written_and_as_spoken(language, sets):
    wrong = []
    for item in sets[language]:
        said = spoken(item)
        for s, fmt in zip(item.spans, formats(item), strict=True):
            if not match(s.kind, s.value, said, language, strict=True).found:
                wrong.append((item.id, s.value, said))
            strict = fmt not in ("date:slash", "date:dash")  # strict wants a month's name; figures have none
            if not match(s.kind, s.value, item.text, language, strict=strict).found:
                wrong.append((item.id, s.value, item.text))
    assert not wrong


def test_the_strict_scorer_rejects_a_changed_digit(sets):
    for language, items in sets.items():
        for item in items:
            for s in item.spans:
                if s.kind.value in ("phone", "code") and s.value[-1].isdigit():
                    other = s.value[:-1] + str((int(s.value[-1]) + 1) % 10)
                    assert not match(s.kind, other, spoken(item), language, strict=True).found, item.id


def test_the_value_finder_finds_the_rest(sets):
    wrong = []
    for language, items in sets.items():
        for item in items:
            found = find_entities(item.text, language)
            for s, fmt in zip(item.spans, formats(item), strict=True):
                if s.kind.value not in FOUND or fmt.startswith(NOT_FOUND):
                    continue
                if not any(e.kind == s.kind and e.value == s.value and e.char_start < s.char_end
                           and s.char_start < e.char_end for e in found):
                    wrong.append((item.id, item.text, s.kind.value, s.value, found))
    assert not wrong


def test_nothing_else_in_a_line_looks_like_a_value(sets):
    for language, items in sets.items():
        for item in items:
            for e in find_entities(item.text, language):
                inside = any(e.char_start < s.char_end and s.char_start < e.char_end for s in item.spans)
                assert inside, item.text


def test_values_are_canonical_and_a_line_holds_one_to_three(sets):
    for items in sets.values():
        for item in items:
            assert 1 <= len(item.spans) <= 3
            for s in item.spans:
                assert re.fullmatch(CANONICAL[SpanKind(s.kind)], s.value), (item.id, s.value)
                surface = item.text[s.char_start : s.char_end]
                assert surface == surface.strip()


def test_every_language_has_ranges_decimals_and_24_hour_times_in_every_block(sets):
    for language, items in sets.items():
        for block in (1, 2):
            mine = [i.tags for i in items if f"block:{block}" in i.tags]
            tags = {t.split(":", 1)[1] for line in mine for t in line if t[0].isdigit()}
            for kind in ("amount", "date", "time", "quantity"):
                assert {f"{kind}:range_low", f"{kind}:range_high"} <= tags, (language, block)
            assert {"time:clock_24", "amount:paise", "date:slash", "phone:plus_91"} <= tags, (language, block)
            assert {"quantity:decimal", "quantity:half_quarter"} & tags, (language, block)


def test_voices_and_speeds_are_spread_evenly_over_the_kinds(sets):
    for language, items in sets.items():
        voices, paces = Counter(), Counter()
        for item in items:
            voice, pace = item.tags[-2:]
            assert voice.startswith("voice:") and pace.startswith("pace:")
            voices.update([voice, *((voice, s.kind.value) for s in item.spans)])
            paces.update([pace])
        assert {voices[f"voice:{v}"] for v in (1, 2, 3, 4)} == {42}
        assert paces == {"pace:1.0": 84, "pace:0.7": 42, "pace:1.3": 42}
        cells = [voices[f"voice:{v}", k] for v in (1, 2, 3, 4) for k in ev.KINDS]
        assert 11 <= min(cells) and max(cells) <= 14, language


def test_the_first_42_lines_are_a_fair_sample(sets):
    for items in sets.values():
        kinds = Counter(s.kind.value for i in items[:42] for s in i.spans)
        assert set(kinds) == set(ev.KINDS) and set(kinds.values()) <= {11, 12, 13, 14}


def test_no_sentence_is_used_more_than_four_times(sets):
    for items in sets.values():
        assert max(Counter(i.tags[1] for i in items).values()) <= 4


def test_the_mix_of_codes_phones_and_amounts(sets):
    for language, items in sets.items():
        fmt = Counter(f for i in items for f in formats(i))
        assert sum(n for f, n in fmt.items() if f.startswith("code:long")) == 8
        assert fmt["code:last_four"] == 4
        codes = Counter(slot for i in items for slot in ev_slots(language, i) if slot.startswith("code:"))
        assert codes["code:otp"] + codes["code:pin"] == 10 and codes["code:pincode"] == 4
        assert fmt["phone:toll_free"] + fmt["phone:landline"] + fmt["phone:hyphen"] == 8
        amounts = [float(s.value) for i in items for s in i.spans if s.kind == "amount"]
        assert {150, 1500, 2500} <= set(amounts), language
        assert fmt["amount:round"] >= 14 and sum(a >= 100_000 for a in amounts) <= 15, language


def ev_slots(language: str, item: BenchItem) -> list[str]:
    shape = next(s for s in ev.shapes(language) if s.id == item.tags[1].removeprefix("shape:"))
    return [":".join(slot) for slot in shape.slots()]


def test_the_bench_loader_reads_the_files(monkeypatch, sets):
    from voice_ai.bench import data

    monkeypatch.setattr(data, "DATA_DIR", DATA)
    for language in LANGUAGES:
        assert data.load_items(language) == sets[language]
        assert data.load(language)[0].text == sets[language][0].text
