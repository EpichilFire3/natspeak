"""Spoken syllables for Hindi and Marathi, after schwa deletion.

Rules (NEEDS_NATIVE_REVIEW):
- Word-final schwa is dropped, except in one-akshara words, after short i/u + य (प्रिय), and after
  a final conjunct that cannot be said without it: rising sonority in Hindi (मित्र), any conjunct
  in Marathi (शब्द).
- Medial schwa is dropped right to left between a vowel and a single consonant that has a spoken
  vowel (VC_CV): लड़का -> लड़|का. Hindi only by default; see schwa_exceptions.yaml.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

from .akshara import Akshara, parse_aksharas
from .tokens import is_latin, is_number

NEEDS_NATIVE_REVIEW = True


@lru_cache
def _rules() -> dict:
    data = yaml.safe_load(Path(__file__).with_name("schwa_exceptions.yaml").read_text("utf-8"))
    for lang, words in data["exceptions"].items():
        data["exceptions"][lang] = {unicodedata.normalize("NFC", k): v for k, v in (words or {}).items()}
    return data


def _sonority(consonant: str) -> int:
    c = unicodedata.normalize("NFD", consonant)[0]
    if c == "य":
        return 5
    if c in "रऱलळव":
        return 4
    if c in "ङञणनम":
        return 3
    if c in "शषसह":
        return 2
    return 1


def _keeps_final_schwa(aks: list[Akshara], language: str) -> bool:
    last = aks[-1]
    if sum(a.has_vowel for a in aks) == 1 or last.modified:
        return True
    if len(last.consonants) > 1:
        if language == "mr-IN":
            return True
        return _sonority(last.consonants[-1]) > _sonority(last.consonants[-2])
    return last.consonants == ("य",) and aks[-2].matra in ("ि", "ु", "इ", "उ")


def _devanagari(word: str, language: str) -> list[str]:
    aks = parse_aksharas(word)
    spoken = [a.has_vowel for a in aks]
    if aks[-1].inherent and not _keeps_final_schwa(aks, language):
        spoken[-1] = False
    if _rules()["medial_deletion"].get(language, True):
        for i in range(len(aks) - 2, 0, -1):
            a, nxt = aks[i], aks[i + 1]
            if (
                a.inherent
                and not a.modified
                and len(a.consonants) == 1
                and spoken[i - 1]
                and spoken[i + 1]
                and len(nxt.consonants) == 1
            ):
                spoken[i] = False
    out: list[str] = []
    lead = ""
    for a, s in zip(aks, spoken, strict=True):
        if s:
            out.append(lead + a.text)
            lead = ""
        elif out:
            out[-1] += a.text
        else:
            lead += a.text
    if lead:
        out.append(lead)
    return out


def _latin(word: str) -> list[str]:
    """Rough English syllables by vowel group; short all-capital words are spelled out."""
    if word.isupper() and len(word) <= 5:
        return list(word)
    starts = [m.start() for m in re.finditer(r"[aeiouy\u00e0-\u024f]+", word, re.I)]
    if len(starts) > 1 and re.search(r"([^aeiouyl]|[aeiouy]l)e$", word, re.I):
        starts.pop()  # silent final e
    cuts = [0] + [s - 1 if word[s - 1].lower() not in "aeiouy" else s for s in starts[1:]] + [len(word)]
    return [word[a:b] for a, b in zip(cuts, cuts[1:], strict=False) if b > a]


def syllables(word: str, language: str) -> list[str]:
    """Spoken syllables of one token; never empty.

    The parts join back to the word, except for number tokens, which give the syllables of the
    words they are read as.
    """
    if not word:
        return []
    if is_number(word):
        from .normalize import normalize
        from .tokens import tokenize_words

        spoken = [w for w, _, _ in tokenize_words(normalize(word, language).text) if not is_number(w)]
        return [s for w in spoken for s in syllables(w, language)] or [word]
    if is_latin(word):
        return _latin(word) or [word]
    exc = _rules()["exceptions"].get(language, {}).get(unicodedata.normalize("NFC", word))
    if exc:
        return list(exc)
    return _devanagari(word, language) or [word]


def syllable_count(word: str, language: str) -> int:
    return len(syllables(word, language))
