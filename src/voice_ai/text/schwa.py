"""Spoken syllables: Hindi, Marathi and Gujarati after schwa deletion, and Indian English.

Indic rules (NEEDS_NATIVE_REVIEW):
- Word-final schwa is dropped, except in one-akshara words, after short i/u + य (प्रिय), and after
  a final conjunct that cannot be said without it: rising sonority in Hindi and Gujarati (मित्र),
  any conjunct in Marathi (शब्द).
- Medial schwa is dropped right to left between a vowel and a single consonant that has a spoken
  vowel (VC_CV): लड़का -> लड़|का. Not in Marathi by default; see schwa_exceptions.yaml.
- Gujarati writes its case endings onto the noun, so they come off first and the noun follows the
  word-final rules and the exception list: ભાવનગરમાં -> ભાવ|ન|ગર|માં. Place names in -નગર are split the
  same way: મણિનગર -> મ|ણિ|ન|ગર.

English rules: mask the letters that are not vowels where they stand (the u of "queue", the y of "yes",
a silent e), split vowel groups that are two vowels (me-di-a), then give each vowel the consonants that
can start a syllable. Words the rules get wrong are in schwa_exceptions.yaml. They follow careful Indian
English, so "comfortable" keeps four syllables.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

from .akshara import VIRAMA, Akshara, parse_aksharas, to_devanagari
from .tokens import is_latin, is_number

NEEDS_NATIVE_REVIEW = True

GU_ENDINGS = ("માં", "થી", "નો", "ની", "નું", "નાં", "ના", "ને")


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


def _indic(word: str, language: str) -> list[str]:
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


_C = "[b-df-hj-np-tv-z]"
_SOFT = r"(?<![sxzcg])(?<!ch)(?<!sh)"  # after these the e of -es is spoken
_CLE = r"(?<![^aeiouylrw'\W]l)(?<![^aeiouylrw'\W]r)"  # ta-ble, cen-tre: the e stands for a vowel
# Second halves of compounds: the e before them is silent (nine-teen, ware-house, drive-way). Left out are
# endings that follow a spoken e as often as not: -phone (telephone), -gate (delegate), -port (teleport).
_SECOND = (
    "teen|teenth|hold|holder|house|sale|saler|line|liner|wise|way|view|side|time|work|worker|land|ward|where"
    "|over|some|stone|wood|field|dale|ville|yard|room|store|shop|book|back|up|out|away|less|like|man|men|most"
    "|bound|hand|boat|guard|keeper|keeping|maker|making|mark|mail|paper|word"
)
_MASKS = [
    (r"(?<=q)u|(?<=g)u(?=[aeiy])", "w"),  # question, guest, league
    (r"^y(?=[aeiou])|(?<=[aeiou])y(?=[aeiou])|(?<=[^aeiouy'])y(?=[aou])", "j"),  # yes, player, canyon
    (
        rf"(?<={_C}){_CLE}e(?=$|d$(?<![td]ed)|(?:ment(?:s|al)?|ful(?:ly)?|less(?:ly)?|ly|ness|ty)$)"
        rf"|(?<={_C}){_CLE}{_SOFT}e(?='?s$)"
        rf"|(?<=^som|^hom|^tim|^lif|^nam|^not|^fir|^saf|^car|^wir|^sid)e(?={_C}[a-z]{{2,}})"
        rf"|(?:(?<=[aeiouy]{_C})|(?<=[aeiouy]{_C}{_C})){_CLE}e(?=(?:{_SECOND})s?$)"
        r"|(?<=^her)e(?=by|with|in|after|of|to)|(?<=^ther|^wher)e(?=by|with|in|after|of|to)",
        "_",
    ),
]
_HIATUS = re.compile(
    r"(?<=[^tcsx]i)(?=a(?!g[e_]))|(?<=i)(?=ate)"  # media, associate; not initial, marriage
    r"|(?<=i)(?=o)(?!(?<=[tcsgnlxh]i)on)(?!(?<=[tcxg]i)ous)"  # period, serious; not action, cautious
    r"|(?<=i)(?=u|et|est$|ers?$)|(?<=[^tcsh]i)(?=en[ct])"  # premium, variety, carrier, client; not patient
    r"|(?<=[eiouy])(?=ing)|(?<=y)(?=er)"  # being, going, flyer
    r"|(?<=u)(?=a|ou|en[ct])"  # actual, continuous, fluent
    r"|(?<=o)(?=e[mt])|(?<=cre)(?=at(?!u))|(?<=^[dr]e)(?=u|act|app|ins|iss)"  # poem, create, react
    r"|(?<=[^g]e)(?=o(?!p))|(?<=e)(?=um)"  # video, museum
    r"|(?<=^co)(?=opera|ordin)|(?<=^re)(?=alit)"  # cooperate, coordinate, reality
)
# The last three are consonants said as a syllable: didn't, prism, it'll.
_NUCLEUS = re.compile(r"[aeiouy\u00e0-\u024f]+|(?<=[dst])n(?='t$)|(?<=[aeiouy]s|th)m$|(?<=[dst]')l(?=l$)")
_ONSET = re.compile(r"(?:s[cpt]r|spl|[bcfgp]l|[bcdfgpt]r|(?:ch|sh|th)r|[cgpstw]h|[dgqst]w|.)$")


def _latin_exception(word: str) -> list[str] | None:
    """Parts from the exception list, in the word's own capitals. A plural or 's joins the last part."""
    table = _rules()["exceptions"]["en-IN"]
    low = word.lower().replace("\u2019", "'")
    ending = next((e for e in ("", "'s", "s") if low.endswith(e) and low[: len(low) - len(e)] in table), None)
    if ending is None:
        return None
    parts, pos = [], 0
    for part in table[low[: len(low) - len(ending)]]:
        parts.append(word[pos : pos + len(part)])
        pos += len(part)
    parts[-1] += word[pos:]
    return parts


def _latin(word: str) -> list[str]:
    """English syllables. Short all-capital words are spelled out (OTP), except those read as words (PIN)."""
    if exc := _latin_exception(word):
        return exc
    spelled = re.fullmatch(r"([A-Z]{1,5})(s?)", word)
    if spelled and spelled[1] not in _rules()["acronym_words"]:
        letters = list(spelled[1])
        return letters[:-1] + [letters[-1] + spelled[2]]
    low = word.lower().replace("\u2019", "'")
    if len(low) != len(word):  # a letter whose small form is longer; none in ordinary text
        return [word]
    for pattern, mask in _MASKS:
        masked = re.sub(pattern, mask, low)
        # A word needs one vowel: the e of "the" is not silent.
        low = masked if _NUCLEUS.search(masked) else low
    splits = {m.start() for m in _HIATUS.finditer(low)}
    nuclei: list[tuple[int, int]] = []
    for m in _NUCLEUS.finditer(low):
        edges = [m.start(), *(i for i in sorted(splits) if m.start() < i < m.end()), m.end()]
        nuclei += zip(edges, edges[1:], strict=False)
    cuts = [0]
    for (_, a), (b, _) in zip(nuclei, nuclei[1:], strict=False):
        between = low[a:b]
        if "_" in between:
            cut = a + between.rindex("_") + 1  # man-age-ment
        elif re.search(r"ck$|x$", between) or not between:
            cut = b
        elif re.fullmatch(rf"{_C}[lr]e[sd]?", low[b - 2 :]):
            cut = b - 2  # lit-tle
        else:
            cut = b - len(_ONSET.search(between)[0])
        cuts.append(cut)
    cuts.append(len(word))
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

        said = normalize(word, language, "v1").text  # one number: the count must not move with the style
        spoken = [w for w, _, _ in tokenize_words(said) if not is_number(w)]
        return [s for w in spoken for s in syllables(w, language)] or [word]
    if is_latin(word):
        return _latin(word) or [word]
    exc = _rules()["exceptions"].get(language, {}).get(unicodedata.normalize("NFC", word))
    if exc:
        return list(exc)
    if language == "gu-IN":
        for ending in GU_ENDINGS:
            stem = word.removesuffix(ending)
            if stem and stem != word and to_devanagari(stem[-1]) not in f"{VIRAMA}\u200c\u200d":
                return syllables(stem, language) + [ending]
        stem = word.removesuffix("નગર")
        if stem and stem != word and to_devanagari(stem[-1]) not in f"{VIRAMA}\u200c\u200d":
            return syllables(stem, language) + ["ન", "ગર"]
    return _indic(word, language) or [word]


def syllable_count(word: str, language: str) -> int:
    return len(syllables(word, language))
