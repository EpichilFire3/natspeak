"""Word tokenisation for Devanagari and Latin text. Offsets index the original string."""

from __future__ import annotations

import re

DIGIT = "0-9\u0966-\u096f"
# Devanagari letters and signs, without the dandas (U+0964-5) and digits (U+0966-F).
DEVA = "\u0900-\u0963\u0970-\u097f"
JOINERS = "\u200c\u200d"

_D = f"[{DIGIT}]"
TOKEN_RE = re.compile(
    rf"(?P<date>{_D}{{1,2}}([/.-]){_D}{{1,2}}\2{_D}{{4}}(?!{_D})|{_D}{{1,2}}/{_D}{{1,2}}/{_D}{{2}}(?!{_D}))"
    rf"|(?P<time>{_D}{{1,2}}:{_D}{{2}}(?!{_D}))"
    rf"|(?P<number>(?:[₹$]\s?)?{_D}+(?:,{_D}+)*(?:\.{_D}+)?%?)"
    rf"|(?P<deva>[{DEVA}][{DEVA}{JOINERS}]*)"
    rf"|(?P<latin>[A-Za-z\u00c0-\u024f]+(?:['\u2019][A-Za-z]+)*)"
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
    return any(c.isdigit() for c in word)


def is_latin(word: str) -> bool:
    return bool(re.match(r"[A-Za-z\u00c0-\u024f]", word))
