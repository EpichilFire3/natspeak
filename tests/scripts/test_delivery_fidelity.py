"""Detector and arithmetic of scripts/delivery_fidelity.py on made-up signals. No network, no kit audio."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "delivery_fidelity.py"
spec = importlib.util.spec_from_file_location("delivery_fidelity", PATH)
df = importlib.util.module_from_spec(spec)
spec.loader.exec_module(df)

SR = 24000


def tone(seconds, hz=150.0, amp=0.3):
    t = np.arange(round(seconds * SR)) / SR
    return amp * sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3))


def quiet(seconds, amp=1e-4):
    return amp * np.random.default_rng(0).standard_normal(round(seconds * SR))


@pytest.mark.parametrize("gap", [0.03, 0.2, 0.3, 0.45])
def test_a_silence_is_measured_to_a_few_ms(gap):
    found = df.silences(np.concatenate([tone(1), quiet(gap), tone(1)]), SR)
    assert len(found) == 1
    assert df.length_ms(found[0]) == pytest.approx(1000 * gap, abs=6)
    assert found[0][0] == pytest.approx(1.0, abs=0.005)


def test_short_dips_and_soft_speech_are_not_silence():
    assert df.silences(np.concatenate([tone(1), quiet(0.010), tone(1)]), SR) == []
    assert df.silences(np.concatenate([tone(1), tone(0.3, amp=0.3 * 10 ** (-25 / 20)), tone(1)]), SR) == []


def test_a_tick_inside_a_pause_splits_it():
    x = np.concatenate([tone(1), quiet(0.1), tone(0.01), quiet(0.2), tone(1)])
    assert [round(df.length_ms(s), -1) for s in df.silences(x, SR)] == [100, 200]


def test_silence_at_takes_the_longest_near_the_edge_and_nothing_far_away():
    found = [(0.5, 0.6), (1.0, 1.03), (1.06, 1.3), (2.0, 2.9)]
    assert df.silence_at(found, 1.0, 1.02) == (1.06, 1.3)
    assert df.silence_at(found, 1.6, 1.7) is None
    assert df.length_ms(None) == 0.0


def test_stretch_takes_the_pauses_out():
    # 2 s value made 15 % longer, with 0.5 s of pauses added.
    assert df.stretch_of(10.0, 10.8, 0.5, 2.0) == pytest.approx(0.15)
    assert df.stretch_of(10.0, 10.3, 0.0, 2.0) == pytest.approx(0.15)


def test_windows_count_the_second_edge_from_the_end():
    words = [
        {"char_start": 0, "char_end": 3, "start": 0.0, "end": 0.5},
        {"char_start": 4, "char_end": 7, "start": 0.6, "end": 1.0},
        {"char_start": 8, "char_end": 11, "start": 1.0, "end": 1.6},
        {"char_start": 12, "char_end": 15, "start": 1.7, "end": 2.0},
    ]
    times = df.value_times(words, 4, 11)
    assert (times["start"], times["end"]) == (0.6, 1.6)
    where = df.edge_windows(times, 2.0, 2.5)
    assert where["before"] == (0.5, 0.6)
    assert where["after"] == pytest.approx((2.1, 2.2))
    assert set(df.edge_windows(df.value_times(words, 12, 15), 2.0, 2.0)) == {"before"}


def test_piece_windows_find_both_joins_of_a_stitched_clip():
    first, value, last = tone(1.0), tone(0.8), tone(1.2)
    pieces = [
        (np.concatenate([first, quiet(0.15)]), SR),
        (value, SR),
        (np.concatenate([quiet(0.1), last]), SR),
    ]
    clip = np.concatenate([first, np.zeros(round(0.3 * SR)), value, np.zeros(round(0.2 * SR)), last])
    where = df.piece_windows(pieces, len(clip) / SR, 1)
    found = df.silences(clip, SR)
    assert df.length_ms(df.silence_at(found, *where["before"])) == pytest.approx(300, abs=6)
    assert df.length_ms(df.silence_at(found, *where["after"])) == pytest.approx(200, abs=6)
    assert set(df.piece_windows(pieces[:2], 2.0, 1)) == {"before"}


def test_a_hard_cut_is_a_step_and_a_faded_one_is_not():
    x = np.concatenate([tone(1), np.zeros(SR // 5), tone(1)])
    cut = x.copy()
    cut[SR : SR + 200] = 0.5  # a block that starts and stops at once
    assert df.step_ratio(cut, SR, 1.0) > 1.0
    faded = x.copy()
    ramp = np.linspace(1, 0, 240)
    faded[SR - 240 : SR] *= ramp
    assert df.step_ratio(faded, SR, 1.0) < 1.0


def test_envelope_match_sees_a_change_outside_the_value():
    a = np.concatenate([tone(0.5), quiet(0.2), tone(0.5), quiet(0.2), tone(0.5)])
    assert df.envelope_match(a, a, SR, 1.0, 0.8) == pytest.approx(1.0)
    b = np.concatenate([tone(0.2), quiet(0.2), tone(0.8), quiet(0.2), tone(0.5)])
    assert df.envelope_match(a, b, SR, 1.0, 0.8) < 0.5


def test_pitch_and_level():
    assert df.semitones(df.median_f0(tone(0.5, 150), SR), df.median_f0(tone(0.5, 300), SR)) == pytest.approx(
        12, abs=0.1
    )
    assert df.rms_db(tone(0.5, amp=0.2)) - df.rms_db(tone(0.5, amp=0.1)) == pytest.approx(6.02, abs=0.01)


@pytest.mark.parametrize(
    ("text", "asked", "target"),
    [
        ("खाते पर, ", 300, 300),
        ("the lease is, ", 100, 200),
        ("जी। ", 300, 400),
        ("rupees.", 200, 400),
        ("of ", 300, 300),
    ],
)
def test_stitch_target(text, asked, target):
    assert df.stitch_target(text, asked) == target


def _row(**over):
    row = {
        "line": "x",
        "condition": "W3",
        "status": "ok",
        "stretch": 0.15,
        "kit_clicks": 0,
        "kit_clicks_before_clip": 0,
        "step_clicks": 0,
        "found_lenient": True,
        "found_strict": True,
        "found_lenient_before": True,
        "found_strict_before": True,
    }
    for k in ("before", "after"):
        row |= {f"pause_{k}_ms": 300.0, f"target_{k}_ms": 300.0}
    return row | over


def test_verdicts_follow_the_card():
    good = [_row() for _ in range(10)]
    assert all(ok for ok, _ in df.verdicts(good, "W3").values())
    # 2 of 20 edges off still passes, 3 does not
    off = [_row(pause_before_ms=200.0) for _ in range(3)]
    assert df.verdicts([*good[:8], *off[:2]], "W3")["pauses"][0]
    assert not df.verdicts([*good[:7], *off], "W3")["pauses"][0]
    assert not df.verdicts([*good[:8], _row(stretch=0.3), _row(stretch=0.0)], "W3")["stretch"][0]
    assert not df.verdicts([*good, _row(kit_clicks=1)], "W3")["clicks"][0]
    assert df.verdicts([*good, _row(kit_clicks=1, kit_clicks_before_clip=1)], "W3")["clicks"][0]
    assert not df.verdicts([*good, _row(step_clicks=1)], "W3")["clicks"][0]
    missed = _row(found_strict=False)
    assert df.verdicts([*good, missed], "W3")["found, strict"][0]
    assert not df.verdicts([*good, missed, missed], "W3")["found, strict"][0]
    assert df.verdicts([*good, missed, missed], "W3")["found, lenient"][0]


def test_a_clip_that_was_not_made_fails():
    rows = [
        *(_row() for _ in range(8)),
        *({"line": "y", "condition": "W3", "status": "error"} for _ in range(2)),
    ]
    assert not df.verdicts(rows, "W3")["pauses"][0]
    assert not df.verdicts(rows, "W3")["stretch"][0]
    assert not df.verdicts(rows, "W3")["clicks"][0]
