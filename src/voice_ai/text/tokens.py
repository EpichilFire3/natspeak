"""Word tokenisation for Devanagari, Gujarati and Latin text. Offsets index the original string."""

from __future__ import annotations

import re
from typing import Literal

Script = Literal["devanagari", "gujarati", "latin", "number", "other"]

DIGIT = "0-9\u0966-\u096f\u0ae6-\u0aef"
# Devanagari letters and signs, without the dandas (U+0964-5) and digits (U+0966-F).
DEVA = "\u0900-\u0963\u0970-\u097f"
# Gujarati letters and signs, without the digits (U+0AE6-F), abbreviation sign and rupee sign (U+0AF0-1).
GUJR = "\u0a81-\u0ae3\u0af9-\u0aff"
LATIN = "A-Za-z\u00c0-\u024f"
JOINERS = "\u200c\u200d"

_D = f"[{DIGIT}]"
TOKEN_RE = re.compile(
    rf"(?P<date>{_D}{{1,2}}([/.-]){_D}{{1,2}}\2{_D}{{4}}(?!{_D})|{_D}{{1,2}}/{_D}{{1,2}}/{_D}{{2}}(?!{_D}))"
    rf"|(?P<time>{_D}{{1,2}}:{_D}{{2}}(?!{_D}))"
    rf"|(?P<number>(?:[₹$]\s?)?{_D}+(?:,{_D}+)*(?:\.{_D}+)?%?)"
    rf"|(?P<deva>[{DEVA}][{DEVA}{JOINERS}]*)"
    rf"|(?P<gujr>[{GUJR}][{GUJR}{JOINERS}]*)"
    rf"|(?P<latin>[{LATIN}]+(?:['\u2019][A-Za-z]+)*)"
)


def tokenize_words(text: str) -> list[tuple[str, int, int]]:
    """Return (word, char_start, char_end) in order, without punctuation.

    Hyphenated words split at the hyphen. A number keeps the symbols that are spoken with it
    (₹500, 25%, 3.5, 10:30, 15/08/1947) and is one token.
    """
    out = []
    for m in TOKEN_RE.finditer(text):
        out.append((m[0], m.start(), m.end()))
    return out


def is_number(word: str) -> bool:
    """True when the token has a digit: 0-9, Devanagari or Gujarati."""
    return any(c.isdigit() for c in word)


def is_latin(word: str) -> bool:
    return bool(re.match(f"[{LATIN}]", word))


def script_of(word: str) -> Script:
    """The script of one token, from its first letter. Any digit makes it a number (₹500, १५/०८)."""
    if is_number(word):
        return "number"
    m = re.search(f"(?P<devanagari>[{DEVA}])|(?P<gujarati>[{GUJR}])|(?P<latin>[{LATIN}])", word)
    return m.lastgroup if m else "other"  # type: ignore[return-value]
