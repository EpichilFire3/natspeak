"""Rule-based segmentation of Devanagari and Gujarati words into aksharas (orthographic syllables).

Gujarati has no rules of its own. Unicode lays the two blocks out alike, so each Gujarati code point is
folded onto its Devanagari twin (0x180 lower) and one rule set reads both. The fold keeps the length, so
offsets and the returned text are those of the original word. A parallel rule set would repeat every
range here and every letter table in schwa.py, the segmenter and the synthetic voice.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

CONSONANT = "[\u0915-\u0939\u0958-\u095f\u0978-\u097f]\u093c?"
VIRAMA = "\u094d"
VOWEL = "[\u0904-\u0914\u0960\u0961\u0972-\u0977]"
MATRA = "[\u093a\u093b\u093e-\u094c\u094e\u094f\u0955-\u0957\u0962\u0963]"
MODIFIER = "[\u0900-\u0903]"
_J = "[\u200c\u200d]"

# U+0AF9 is ZHA in both blocks. U+0AFA-F (signs for transliterating Arabic) sit where Devanagari has
# consonants, so they are read as a nukta. Unassigned code points are left alone.
_FOLD = {c: c - 0x180 for c in (*range(0x0A81, 0x0AF0), 0x0AF9) if unicodedata.name(chr(c), "")}
_FOLD |= dict.fromkeys(range(0x0AFA, 0x0B00), 0x093C)

AKSHARA_RE = re.compile(
    rf"(?P<onset>(?:{CONSONANT}{VIRAMA}{_J}?)*{CONSONANT})(?:(?P<dead>{VIRAMA}{_J}?)|(?P<matra>{MATRA}*))"
    rf"(?P<mod>{MODIFIER}*){_J}?"
    rf"|(?P<vowel>{VOWEL}{MATRA}*)(?P<vmod>{MODIFIER}*){_J}?"
    r"|(?P<other>[^\u0900-\u097f]+|.)",
    re.DOTALL,
)


@dataclass(frozen=True)
class Akshara:
    text: str  # as written
    consonants: tuple[str, ...]  # onset cluster, in Devanagari letters for either script
    has_vowel: bool  # False for a trailing halant consonant
    inherent: bool  # the vowel is the unwritten schwa
    modified: bool  # carries anusvara, chandrabindu or visarga
    matra: str = ""  # vowel sign or independent vowel, in Devanagari


def to_devanagari(text: str) -> str:
    """Gujarati code points as their Devanagari twins; everything else unchanged. Keeps the length."""
    return text.translate(_FOLD)


def parse_aksharas(word: str) -> list[Akshara]:
    out = []
    for m in AKSHARA_RE.finditer(to_devanagari(word)):
        text = word[m.start() : m.end()]
        if m["onset"]:
            cons = tuple(re.findall(CONSONANT, m["onset"]))
            dead = bool(m["dead"])
            out.append(
                Akshara(text, cons, not dead, not dead and not m["matra"], bool(m["mod"]), m["matra"] or "")
            )
        elif m["vowel"]:
            out.append(Akshara(text, (), True, False, bool(m["vmod"]), m["vowel"]))
        else:
            out.append(Akshara(text, (), False, False, False))
    return out


def split_aksharas(word: str) -> list[str]:
    """Split a word so that "".join(result) == word. A run of any other script is one unit."""
    return [a.text for a in parse_aksharas(word)]
