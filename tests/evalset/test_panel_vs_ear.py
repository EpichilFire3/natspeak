"""The arithmetic of scripts/panel_vs_ear.py, on made-up counts."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import panel_vs_ear as pve  # noqa: E402


def test_wilson_matches_the_textbook_interval():
    low, high = pve.wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)
    assert pve.wilson(0, 0) == (0.0, 1.0)


def test_kappa():
    assert pve.kappa(20, 15, 5, 10) == pytest.approx(0.4)
    assert pve.kappa(5, 0, 0, 0) is None


def test_the_four_cells_are_told_apart():
    rows = [{"panel": p, "ear": e} for p, e in [(1, 1), (1, 1), (0, 0), (1, 0), (0, 1), (0, 1), (0, 1)]]
    assert pve.cells(rows) == (2, 1, 1, 3)


def test_a_share_of_few_clips_has_no_interval():
    assert pve.share(3, 9) == "3 of 9"
    assert pve.share(5, 10) == "5 of 10, 50% (24 to 76)"


def test_direction_counts_pairs_by_who_heard_which_arm():
    def row(value, arm, panel, ear):
        return {"sets": ["B"], "value": value, "arm": arm, "panel": panel, "ear": ear}

    rows = [row(1, "adaptive", True, 1), row(1, "level0", False, 0),
            row(2, "adaptive", False, 1), row(2, "level0", True, 1)]
    text = pve.direction(rows)
    assert "Panel: rewritten only 1, as written only 1" in text
    assert "Ear: 1 and 0" in text and "both 1, neither 0" in text
