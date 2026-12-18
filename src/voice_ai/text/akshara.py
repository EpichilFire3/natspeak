"""Rule-based segmentation of Devanagari words into aksharas (orthographic syllables)."""

from __future__ import annotations

import re
from dataclasses import dataclass

CONSONANT = "[\u0915-\u0939\u0958-\u095f\u0978-\u097f]\u093c?"
VIRAMA = "\u094d"
VOWEL = "[\u0904-\u0914\u0960\u0961\u0972-\u0977]"
MATRA = "[\u093a\u093b\u093e-\u094c\u094e\u094f\u0955-\u0957\u0962\u0963]"
MODIFIER = "[\u0900-\u0903]"
_J = "[\u200c\u200d]"

AKSHARA_RE = re.compile(
    rf"(?P<onset>(?:{CONSONANT}{VIRAMA}{_J}?)*{CONSONANT})(?:(?P<dead>{VIRAMA}{_J}?)|(?P<matra>{MATRA}*))"
    rf"(?P<mod>{MODIFIER}*){_J}?"
    rf"|(?P<vowel>{VOWEL}{MATRA}*)(?P<vmod>{MODIFIER}*){_J}?"
    r"|(?P<other>[^\u0900-\u097f]+|.)",
    re.DOTALL,
)


@dataclass(frozen=True)
class Akshara:
    text: str
    consonants: tuple[str, ...]  # onset cluster
    has_vowel: bool  # False for a trailing halant consonant
    inherent: bool  # the vowel is the unwritten schwa
    modified: bool  # carries anusvara, chandrabindu or visarga
    matra: str = ""


def parse_aksharas(word: str) -> list[Akshara]:
    out = []
    for m in AKSHARA_RE.finditer(word):
        if m["onset"]:
            cons = tuple(re.findall(CONSONANT, m["onset"]))
            dead = bool(m["dead"])
            out.append(
                Akshara(m[0], cons, not dead, not dead and not m["matra"], bool(m["mod"]), m["matra"] or "")
            )
        elif m["vowel"]:
            out.append(Akshara(m[0], (), True, False, bool(m["vmod"]), m["vowel"]))
        else:
            out.append(Akshara(m[0], (), False, False, False))
    return out


def split_aksharas(word: str) -> list[str]:
    """Split a word so that "".join(result) == word. A non-Devanagari run is one unit."""
    return [a.text for a in parse_aksharas(word)]
