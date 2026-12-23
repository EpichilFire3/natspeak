"""The sentence test set (data/testset/*.jsonl): original lines in Hindi (some of them Hinglish), Marathi,
Gujarati and Indian English."""

from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path
from typing import get_args

from voice_ai.contracts import Language, TestItem

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTSET_DIR = REPO_ROOT / "data" / "testset"
ALL_LANGUAGES: tuple[str, ...] = get_args(Language)
DEFAULT_LANGUAGES = ("hi-IN", "mr-IN")


def strip_punctuation(text: str) -> str:
    """Drop punctuation and collapse spaces. Hyphens become spaces; apostrophes inside words stay."""
    text = re.sub(r"[-\u2013\u2014\u2026]", " ", text)
    text = re.sub(r"(?<!\w)['\u2019]|['\u2019](?!\w)", "", text)
    text = re.sub(r"[।॥,.?!;:\"\u201c\u201d\u2018()\[\]]", "", text)
    return " ".join(text.split())


def make_item(
    id: str, language: str, register: str, text: str, sweep: bool = False, hinglish: bool = False
) -> TestItem:
    return TestItem(
        id=id,
        language=language,
        register=register,
        punctuated=text,
        unpunctuated=strip_punctuation(text),
        in_sweep_subset=sweep,
        hinglish=hinglish,
    )


def load_testset(
    root: str | Path = "data/testset", languages: Collection[str] = DEFAULT_LANGUAGES
) -> list[TestItem]:
    """Load the items in these languages, sorted by file name.

    Gujarati and English must be asked for (languages=ALL_LANGUAGES): the probe sends every item it gets
    to paid providers, so new sentences must not widen its plan by themselves. A relative root is tried
    from the current folder, then from the repo root, so this works wherever it is called from.
    """
    path = Path(root)
    if not path.is_absolute() and not path.is_dir():
        path = REPO_ROOT / path
    files = sorted(path.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no test set files in {path}")
    items = [
        TestItem.model_validate_json(line)
        for f in files
        for line in f.read_text("utf-8").splitlines()
        if line.strip()
    ]
    if len({i.id for i in items}) != len(items):
        raise ValueError("duplicate test item ids")
    return [i for i in items if i.language in languages]


def char_counts(items: list[TestItem]) -> dict[str, int]:
    """Characters in each item's punctuated text (what a vendor would bill)."""
    return {i.id: len(i.punctuated) for i in items}
