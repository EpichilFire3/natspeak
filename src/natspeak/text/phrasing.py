"""Suggest phrase breaks (`//`) before clause words. A suggestion to edit, not a parser."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from .tokens import tokenize_words

NEEDS_NATIVE_REVIEW = True
CONFIG = Path(__file__).resolve().parents[3] / "config" / "phrasing_words.yaml"
BREAK = "//"


@lru_cache
def _config(path: Path) -> dict:
    return yaml.safe_load(path.read_text("utf-8"))


def suggest_phrases(text: str, language: str, config: Path = CONFIG) -> str:
    """Insert `// ` before clause words. Removing every `// ` this adds gives the text back.

    Skipped where punctuation or a `//` already marks the break, and where either side would be
    very short: two nouns joined by "and" should stay together.
    """
    cfg = _config(Path(config))
    clause_words = set(cfg["languages"].get(language, []))
    only_after = cfg.get("only_after", {}).get(language, {})
    words = tokenize_words(text)
    cuts = []
    since = 0  # words since the last break
    for i, (word, start, _) in enumerate(words):
        gap = text[words[i - 1][2] : start] if i else ""
        if i and gap.strip(" -\t"):
            since = 0
        left = 1
        while i + left < len(words) and not text[words[i + left - 1][2] : words[i + left][1]].strip(" -\t"):
            left += 1
        opens = word in clause_words and (word not in only_after or i and words[i - 1][0] in only_after[word])
        if opens and since >= cfg["min_words_before"] and left > cfg["min_words_after"]:
            cuts.append(start)
            since = 0
        since += 1
    for c in reversed(cuts):
        text = f"{text[:c]}{BREAK} {text[c:]}"
    return text
