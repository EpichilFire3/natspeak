"""What went wrong, and what was right but hard to follow, in a finished benchmark run (docs/eval-plan.md).

`load` joins a run's stored files into one `Value` per value, version and line condition: the panel's verdict
and what each judge wrote. `measure` counts from those and from nothing else: no audio is read, no recogniser
is called, and no verdict is changed. What the files cannot show is returned as `missing(reason)`, never
guessed. `to_markdown` prints the result. The command is scripts/eval_measures.py.

A fault is read off one judge's transcript, by the number reader that also scores (`text.entities`), so a
fault can be the judge's own. It therefore counts for a value only when two judges show it, or when a single
judge is able to show it, and then it is marked so. The word lists here need a native speaker's check.

(The acoustic measures of one clip, pauses and pitch, are in `analysis.measures`.)
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

from natspeak.adapt.bench_run import ROOT, UNSCORED, clip_id, load_clips, load_meta, read_jsonl
from natspeak.adapt.report import (
    AS_WRITTEN,
    NATURAL,
    SOFT_KINDS,
    Difference,
    _table,
    _with_ci,
    error_difference,
    interval_result,
    one_interval_run,
    resample_units,
    rewritten_name,
    source_lines,
    wilson,
)
from natspeak.text import entities as E
from natspeak.text import spoken, style_v3

PHONE = "phone"
CLEAN = "wideband"
CHANNELS = {CLEAN: "clean", PHONE: "phone", "phone_noisy": "phone, babble at 10 dB", "phone_bad": "bad phone",
            "phone_quiet": "quiet phone"}
VERSIONS = (AS_WRITTEN.value, NATURAL.value)
SOFT = tuple(k.value for k in SOFT_KINDS)
CHARACTER_KINDS = ("phone", "code")
NUMBER_KINDS = ("amount", "quantity")

# ---------------------------------------------------------------- the faults, most serious first

ABSENT = "value absent"
MAGNITUDE = "wrong magnitude"
OTHER_UNIT = "wrong unit or currency"
NO_UNIT = "unit or currency missing"
SWAPPED_DATE = "day and month swapped"
NO_MONTH = "month not named"
PART_OF_DATE = "day or year missing"
HALF_LOST = "AM, PM or part of day lost"
HALF_WRONG = "AM, PM or part of day wrong"
DROPPED, ADDED, SWAPPED, CHANGED = "digit dropped", "digit added", "digits swapped", "digit changed"
OTHER_VALUE = "another value or other words"
AS_NUMBER = "read as one number"
OTHER_LANGUAGE = "digits in another language"

DIGIT_FAULTS = (DROPPED, ADDED, SWAPPED, CHANGED)
RANKED = (ABSENT, MAGNITUDE, OTHER_UNIT, NO_UNIT, SWAPPED_DATE, NO_MONTH, PART_OF_DATE, HALF_LOST, HALF_WRONG,
          *DIGIT_FAULTS, OTHER_VALUE, AS_NUMBER, OTHER_LANGUAGE)
APPLIES = {
    ABSENT: None, OTHER_VALUE: None, MAGNITUDE: NUMBER_KINDS, OTHER_UNIT: NUMBER_KINDS, NO_UNIT: NUMBER_KINDS,
    SWAPPED_DATE: ("date",), NO_MONTH: ("date",), PART_OF_DATE: ("date",), HALF_LOST: ("time",),
    HALF_WRONG: ("time",), **dict.fromkeys((*DIGIT_FAULTS, AS_NUMBER, OTHER_LANGUAGE), CHARACTER_KINDS),
}
RANKING = ("What was lost ranks above how it was said: a value that is absent, then its size, its unit or "
           "currency, its month or half of the day, its digits, any other wrong value, and last a value read "
           "as one number or in another language. A value counts once, under the first of these.")
DIGITS_DIFFER = "digits wrong, judges differ on how"
NO_AUDIO = "no audio was made"
UNANSWERED = "no answer from two judges"
UNSETTLED = "no fault that enough judges show"

_REASON = {
    E.OTHER_CURRENCY: OTHER_UNIT, E.MONTH_NOT_NAMED: NO_MONTH, E.DAY_MONTH_SWAPPED: SWAPPED_DATE,
    "year missing": PART_OF_DATE, "day missing": PART_OF_DATE, E.HALF_OF_DAY_MISSING: HALF_LOST,
    E.OTHER_HALF_OF_DAY: HALF_WRONG,
}


def _keys(words: str) -> frozenset[str]:
    return frozenset(E._fold(w) for w in words.split())


# English digit words as they are written in Devanagari and Gujarati.
_ENGLISH_DIGITS = _keys(
    "zero one two three four five six seven eight nine "
    "ज़ीरो झिरो झीरो वन टू थ्री थ्रि त्री फोर फ़ोर फाइव फ़ाइव फाइव्ह फाईव्ह फाईव सिक्स सेवन सेवेन "
    "सेव्हन एट ऐट एइट आइट एईट नाइन नाईन "
    "ઝીરો જીરો વન ટુ ટૂ થ્રી ત્રી ફોર ફાઇવ ફાઈવ સિક્સ સેવન એઇટ એટ એઈટ નાઇન નાઈન"
)
# How a unit starts, in the four languages. A counted thing ("installments", "photos") is no unit here.
_UNITS = {name: tuple(E._fold(w) for w in words.split()) for name, words in {
    "percent": "प्रतिशत परसेंट पर्सेंट फ़ीसदी टक्क टका ટકા પર્સન્ટ percent",
    "minute": "मिनट मिनिट मिनीट मिन्ट મિનિટ મિનટ મિનેટ મિન્ટ minute",
    "hour": "घंट घण्ट तास कलाक કલાક hour",
    "second": "सेकंड सेकेंड सेकंद સેકન્ડ second",
    "day": "दिन दिवस દિવસ day",
    "month": "महीन महिन મહિન month",
    "year": "साल वर्ष વર્ષ year",
    "kilo": "किलो કિલો kilo kg",
    "litre": "लिटर लीटर લિટર લીટર litre liter",
}.items()}
_WORD = re.compile(r"[A-Za-z']+|[\u0900-\u0963\u0970-\u097f\u200c\u200d]+"
                   r"|[\u0a80-\u0ae5\u0af0-\u0aff\u200c\u200d]+|[%₹]")


# ---------------------------------------------------------------- one judge's reading of a phone or code


class Reading(NamedTuple):
    chars: str
    said: str  # the stretch of the transcript
    edits: dict[str, int]
    distance: int


def edits(want: str, got: str) -> dict[str, int]:
    """Characters dropped, added, changed and swapped with their neighbour on the shortest way from `want` to
    `got`. A swap costs two, so that the costs add up to the plain edit distance; between equal ways a swap
    is taken first, then a change."""
    rows, cols = len(want) + 1, len(got) + 1
    cost = [[i + j if not i or not j else 0 for j in range(cols)] for i in range(rows)]

    def swaps(i: int, j: int) -> bool:
        return i > 1 and j > 1 and want[i - 2 : i] == got[j - 2 : j][::-1] and want[i - 1] != got[j - 1]

    for i in range(1, rows):
        for j in range(1, cols):
            ways = [cost[i - 1][j - 1] + (want[i - 1] != got[j - 1]), cost[i - 1][j] + 1, cost[i][j - 1] + 1]
            if swaps(i, j):
                ways.append(cost[i - 2][j - 2] + 2)
            cost[i][j] = min(ways)
    out = dict.fromkeys(DIGIT_FAULTS, 0)
    i, j = rows - 1, cols - 1
    while i or j:
        here = cost[i][j]
        if i and j and want[i - 1] == got[j - 1] and here == cost[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif swaps(i, j) and here == cost[i - 2][j - 2] + 2:
            out[SWAPPED] += 1
            i, j = i - 2, j - 2
        elif i and j and here == cost[i - 1][j - 1] + 1:
            out[CHANGED] += 1
            i, j = i - 1, j - 1
        elif i and here == cost[i - 1][j] + 1:
            out[DROPPED] += 1
            i -= 1
        else:
            out[ADDED] += 1
            j -= 1
    return out


def _errors(found: dict[str, int]) -> int:
    return sum(found.values()) + found[SWAPPED]


def _plain(kind: str, value: str) -> str:
    want = "".join(c for c in value.upper() if c.isalnum())
    return (E._as_phone(want) or want) if kind == "phone" else want


def closest_reading(kind: str, value: str, text: str, others: frozenset[str] = frozenset()) -> Reading | None:
    """The stretch of digits and letters nearest to `value`. None when more than half of its characters would
    be wrong: then it is not a reading of this value. `others` are the line's other values, never taken."""
    want, phone = _plain(kind, value), kind == "phone"
    letters = any(c.isalpha() for c in want)
    shown = E._code_text(text) if not phone else text
    best: Reading | None = None
    for run in E._runs(shown, E._items(shown, spelled_out=letters)):
        whole = sum(len(i.chars) for i in run)
        # A run much longer than the value holds more than the value: a second saying, or another number.
        spans = [(0, len(run))] if whole <= 1.5 * len(want) else [
            (a, b) for a in range(len(run)) for b in range(a + 1, len(run) + 1)
            if sum(len(i.chars) for i in run[a:b]) <= 1.5 * len(want)
        ]
        for a, b in spans:
            chars = "".join(i.chars for i in run[a:b])
            if "O" not in want:
                chars = chars.replace("O", "0")
            forms = [chars]
            if phone:
                forms += [chars[len(p) :] for p in ("91", "0") if chars.startswith(p)]
            for got in forms:
                if not got or (got in others and got != want):
                    continue
                found = edits(want, got)
                if best is None or _errors(found) < best.distance:
                    best = Reading(got, text[run[a].start : run[b - 1].end], found, _errors(found))
    return best if best and 2 * best.distance <= len(want) else None


def first_saying(kind: str, value: str, text: str, others: frozenset[str] = frozenset()) -> Reading | None:
    """The value as it was said before "I repeat" where that is heard and the value stands before it."""
    again = E._AGAIN.search(text)
    first = closest_reading(kind, value, text[: again.start()], others) if again else None
    return first or closest_reading(kind, value, text, others)


def _read_as_number(said: str) -> bool | None:
    """True: a hundred, thousand, lakh or crore inside it. None: written in figures, so nobody can tell.
    "Eighteen hundred" is the usual way to say 1800, so it does not count."""
    toks = E._tokens(said)
    words = 0
    for k, t in enumerate(toks):
        if t.cat == "scale" or (t.cat == "fused" and t.val < 1100):
            return True
        if t.cat == "hundred":
            before = toks[k - 1] if k else None
            if before is None or before.cat != "unit" or not 11 <= Decimal(before.val) <= 99:
                return True
        words += t.type == "word" and E._is_number_word(t)
    return False if words >= 2 else None


def _in_other_language(said: str, language: str) -> bool | None:
    """True: two or more digit words of English in an Indian-language line, or the other way about."""
    english = own = 0
    for t in E._tokens(said):
        if t.type == "word" and E._is_number_word(t):
            if E._fold(t.text) in _ENGLISH_DIGITS or t.text.isascii():
                english += 1
            else:
                own += 1
    foreign, native = (own, english) if language == "en-IN" else (english, own)
    return True if foreign >= 2 else False if native >= 2 else None


# ---------------------------------------------------------------- one judge's reading of a number


def _numbers_beside(line: Mapping[str, Any], span: int) -> frozenset[Decimal]:
    """Every number of the line that is not this value: hearing one of them is not hearing this one wrong."""
    s = line["spans"][span]
    rest = line["text"][: s["char_start"]] + " । " + line["text"][s["char_end"] :]
    out = {Decimal(i.val) for i in E._items(rest, parts=True) if i.cat in ("unit", "ordinal")}
    out |= {f.value for f in E._amounts(rest, E._items(rest, parts=True))}
    for k, other in enumerate(line["spans"]):
        if k != span and other["kind"] in (*NUMBER_KINDS, "date", "time"):
            out |= {Decimal(x) for x in re.findall(r"\d+(?:\.\d+)?", other["value"])}
    return frozenset(out)


def _others(line: Mapping[str, Any], span: int) -> frozenset[str]:
    out = set()
    for k, s in enumerate(line["spans"]):
        if k != span and s["kind"] not in SOFT:
            out |= {_plain(s["kind"], s["value"]), *re.findall(r"\d+", s["value"])}
    return frozenset(out)


def _wrong_number(kind: str, value: str, text: str, beside: frozenset[Decimal]) -> str:
    want = Decimal(value.replace(",", ""))
    items = E._items(text, parts=True)
    amounts = E._amounts(text, items)
    marked = [f.value for f in amounts if f.marked and f.value not in beside]
    heard = marked if kind == "amount" and marked else [
        *(f.value for f in amounts if kind == "amount"),
        *(Decimal(i.val) for i in items if i.cat in ("unit", "ordinal")),
    ]
    heard = [v for v in heard if v not in beside and v > 0]
    if not heard:
        return ABSENT
    tens = {Decimal(10) ** k for k in range(1, 8)}
    if want and any(v / want in tens or want / v in tens for v in heard):
        return MAGNITUDE
    return OTHER_VALUE


def _unit_of(word: str) -> str | None:
    key = E._fold(word)
    if key == "%":
        return "percent"
    return next((name for name, starts in _UNITS.items() if key.startswith(starts)), None)


def _next_unit(text: str, end: int, words: int = 2) -> str | None:
    found = [m[0] for m in _WORD.finditer(text, end, end + 40)][:words]
    return next((u for w in found if (u := _unit_of(w))), None)


def wanted_unit(line: Mapping[str, Any], span: int) -> str | None:
    """The unit or "rupee" that belongs to the value in the line itself. None: it has none we know."""
    s = line["spans"][span]
    text = line["text"]
    if s["kind"] == "quantity":
        joined = text[s["char_end"] : s["char_end"] + 1] in ("-", "\u2013")  # the unit of "10-15 minutes"
        return None if joined else _next_unit(text, s["char_end"], 1)
    if s["kind"] != "amount":
        return None
    beside = text[max(0, s["char_start"] - 6) : s["char_end"] + 12]
    return "rupee" if any(t.cat == "rupee" for t in E._tokens(beside)) else None


def _unit_fault(kind: str, value: str, text: str, unit: str) -> str | None:
    """For a number that was heard: another unit after it, none, or (None) the right one. The best of the
    places where the number stands counts."""
    want = Decimal(value.replace(",", ""))
    items = E._items(text, parts=True)
    if kind == "amount":
        said = [f for f in E._amounts(text, items) if f.value == want]
        low = any(a.value == want for a, _ in E._ranges_heard(text, items))  # "five to seven hundred rupees"
        # A judge's own spelling of "rupees" may be one the reader does not know.
        near = [m[0] for f in said for m in _WORD.finditer(text[max(0, f.start - 10) : f.end + 12])]
        spelt = any(_RUPEES_SAID.match(w) or _RUPEES_OWN.match(w) or w == "₹" for w in near)
        return None if low or spelt or not said or any(f.marked for f in said) else NO_UNIT
    places = [i.end for i in items if i.cat in ("unit", "ordinal") and Decimal(i.val) == want]
    after = [_next_unit(text, end) for end in places]
    if not after or unit in after or any(a.value == want for a, _ in E._ranges_heard(text, items)):
        return None
    return OTHER_UNIT if any(after) else NO_UNIT


# ---------------------------------------------------------------- one judge's faults


def judge_faults(
    line: Mapping[str, Any], span: int, text: str, heard: bool, strict: bool = True
) -> tuple[set[str], set[str]]:
    """(faults this transcript shows, faults it cannot show either way) for one value of one line."""
    s, language = line["spans"][span], line["language"]
    kind, value = s["kind"], s["value"]
    shows: set[str] = set()
    blind: set[str] = set()
    if not heard:
        found = E.match(kind, value, text, language, strict=strict)
        same_kind = [o for k, o in enumerate(line["spans"]) if k != span and o["kind"] == kind]
        if found.found:  # the reader has changed since the run was scored; the stored verdict stands
            return shows, blind
        if found.how in _REASON:
            shows.add(_REASON[found.how])
        elif kind in NUMBER_KINDS:
            shows.add(_wrong_number(kind, value, text, _numbers_beside(line, span)))
        elif kind in ("date", "time"):
            # Strict mode answers "no time" when hour and minute are both others; the default mode names it.
            said = found.heard or E.match(kind, value, text, language).heard
            taken = said and any(E.match(kind, o["value"], said, language).found for o in same_kind)
            shows.add(ABSENT if not said or taken else OTHER_VALUE)
        elif kind in SOFT:
            shows.add(ABSENT if not found.heard else OTHER_VALUE)
    if kind in CHARACTER_KINDS:
        read = first_saying(kind, value, text, _others(line, span))
        if read is None:
            shows |= {ABSENT} if not heard else set()
            blind |= {AS_NUMBER, OTHER_LANGUAGE}
        else:
            if not heard:
                shows |= {f for f, n in read.edits.items() if n}
                if not read.distance:  # every character is there, among others or beside a contradiction
                    shows.add(ADDED if found.how != E.SAID_TWO_WAYS else CHANGED)
            for fault, seen in ((AS_NUMBER, _read_as_number(read.said)),
                                (OTHER_LANGUAGE, _in_other_language(read.said, language))):
                if seen is None:
                    blind.add(fault)
                elif seen:
                    shows.add(fault)
    unit = wanted_unit(line, span) if heard else None
    if unit and (fault := _unit_fault(kind, value, text, unit)):
        shows.add(fault)
    return shows, blind


# Faults of form in a value that was heard: True, False, or None where the transcript cannot tell.
_POINT = re.compile(r"\d\.\d")
_SCALE = re.compile(r"लाख|करोड़|करोड|कोटी|લાખ|કરોડ|lakh|crore", re.I)
_RUPEES_SAID = re.compile(r"^(?:(?:रुपी|रूपी|રુપી|રૂપી)(?!य|ય|ए|એ)|rupee|रुपिज|रूपिज|રૂપિસ|રુપિસ|રૂપિઝ)", re.I)
_RUPEES_OWN = re.compile(r"^(?:रु|रू|રુ|રૂ)")
_CLOSING = re.compile(r"^(?:बजे|बचे|वाजता|वाजतां|वाजेता|વાગ્યે|વાગે|વાગ્યા|વાગિયે)")
_JOINING = re.compile(r"^(?:बजकर|बजके|बचकर|बचके|बजाकर|वाजून|वाजुन|વાગીને|વાગી|વાગિને)")


def point_in_rupees(said: str) -> bool | None:
    """"Twelve point five rupees" for ₹12.50, "two point five lakh" for ₹2.5 lakh. A figure with a decimal
    shows it for paise, but not before lakh: a judge may write "2.5 lakh" for "ढाई लाख"."""
    cats = {t.cat for t in E._tokens(said)}
    if "point" in cats:
        return True
    if "paise" in cats:
        return False
    if _POINT.search(said):
        return None if _SCALE.search(said) else True
    return None if any(c.isdecimal() for c in said) else False


def clock_word_twice(around: str) -> bool | None:
    """"दस बजकर तीस मिनट बजे": a closing clock word after a joining one or after "minutes"."""
    words = [m[0] for m in _WORD.finditer(around)]
    seen = False
    for i, w in enumerate(words):
        if _CLOSING.match(w):
            seen = True
            joined = any(_JOINING.match(x) for x in words[max(0, i - 6) : i])
            if joined or (i and _unit_of(words[i - 1]) == "minute"):
                return True
        seen = seen or bool(_JOINING.match(w))
    return False if seen else None


def english_rupees(said: str) -> bool | None:
    words = [m[0] for m in _WORD.finditer(said)]
    if any(_RUPEES_SAID.match(w) for w in words):
        return True
    return False if any(_RUPEES_OWN.match(w) for w in words) else None


def _around(text: str, said: str, before: int, after: int) -> str:
    at = text.find(said)
    return text if at < 0 else text[max(0, at - before) : at + len(said) + after]


FORMS: dict[str, tuple[str, Callable[[str, str], bool | None]]] = {
    '"point" in rupees': ("amounts written with a decimal", lambda t, h: point_in_rupees(h)),
    "clock word said twice": ("times in hi, mr and gu that are not on the hour",
                              lambda t, h: clock_word_twice(_around(t, h, 25, 25))),
    'English "rupees"': ("amounts in hi, mr and gu", lambda t, h: english_rupees(_around(t, h, 12, 12))),
}


def _form_applies(name: str, line: Mapping[str, Any], span: int) -> bool:
    s = line["spans"][span]
    if name == '"point" in rupees':
        return s["kind"] == "amount" and bool(_POINT.search(line["text"][s["char_start"] : s["char_end"]]))
    if line["language"] == "en-IN":
        return False
    if name == "clock word said twice":
        return s["kind"] == "time" and not s["value"].endswith(":00")
    return s["kind"] == "amount"


# ---------------------------------------------------------------- the two sayings of a repeated value


def repeated_spans(line: Mapping[str, Any], sent: str) -> list[int] | None:
    """The phones and codes that `sent` says again, in the order of their second sayings. [] when none is
    repeated, None when the text does not say which."""
    lead = style_v3.LEAD_IN[spoken.lang_code(line["language"])]
    count = sent.count(lead) - line["text"].count(lead)
    taken = [(s["char_start"], s["char_end"]) for s in line["spans"]]
    ends = [(style_v3.sentence_end(line["text"], s["char_end"], taken), k)
            for k, s in enumerate(line["spans"]) if s["kind"] in CHARACTER_KINDS]
    if count <= 0:
        return []
    return [k for _, k in sorted(ends)] if count == len(ends) else None


def two_sayings(line: Mapping[str, Any], order: Sequence[int], text: str) -> dict[int, str]:
    """For each repeated value: "agree", "differ", "one saying not found" or "cannot tell"."""
    leads = list(E._AGAIN.finditer(text))
    if len(leads) != len(order):
        return dict.fromkeys(order, "cannot tell")
    out = {}
    for k, span in enumerate(order):
        s, others = line["spans"][span], _others(line, span)
        until = leads[k + 1].start() if k + 1 < len(leads) else len(text)
        parts = [text[: leads[0].start()],
                 *(text[a.end() : b.start()] for a, b in zip(leads[:k], leads[1 : k + 1], strict=True))]
        first = [r for p in parts if (r := closest_reading(s["kind"], s["value"], p, others))]
        second = closest_reading(s["kind"], s["value"], text[leads[k].end() : until], others)
        if not first or second is None:
            out[span] = "one saying not found" if first or second else "cannot tell"
        else:
            out[span] = "agree" if min(first, key=lambda r: r.distance).chars == second.chars else "differ"
    return out


# ---------------------------------------------------------------- loading a run


@dataclass
class Answer:
    heard: bool
    text: str | None  # None: the judge gave no answer
    said: str | None = None  # the stretch the matcher compared


@dataclass
class Value:
    """One value in one version on one line condition."""

    line: str
    span: int
    kind: str
    language: str
    version: str
    channel: str
    heard: bool | None  # the panel's verdict; None where no panel sat
    judges: dict[str, Answer] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, int]:
        return self.line, self.span


@dataclass
class Run:
    folder: Path
    meta: dict[str, Any]
    vendor: str
    simulated: bool
    values: list[Value]
    lines: dict[str, dict[str, Any]]  # utterances by id, as they were run
    tags: dict[str, list[str]]
    records: dict[tuple[str, str], dict[str, Any]]  # traces.jsonl by line and version
    judge_names: list[str]

    def at(self, channel: str) -> dict[tuple[str, int], dict[str, Value]]:
        out: dict[tuple[str, int], dict[str, Value]] = defaultdict(dict)
        for v in self.values:
            if v.channel == channel:
                out[v.key][v.version] = v
        return out


def _folder(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() or path.exists() else ROOT / path


def _row_key(r: Mapping[str, Any]) -> tuple[str, int]:
    names = ("utterance_id", "provider", "model", "voice", "condition", "channel")
    return clip_id(*(r[k] for k in names)), r["span_index"]


def _answer(row: Mapping[str, Any] | None) -> Answer:
    if row is None or not row["recogniser"]:
        return Answer(False, None)
    return Answer(row["correct"] is True, row["transcript"], row["heard"])


def load(folder: Path, judged: Sequence[Path] = ()) -> Run:
    """A finished run. `judged`: copies of the same run that one recogniser scored alone, for the line
    conditions no panel heard (docs/adapt-runbook.md, "Judging")."""
    folder = Path(folder)
    meta = load_meta(folder)
    rows = [r for r in read_jsonl(folder / "rows.jsonl") if r["condition"] in VERSIONS]
    vendors = sorted({(f"{r['provider']} {r['model']}", r["voice"]) for r in rows})
    if len(vendors) != 1:
        raise ValueError(f"{folder} holds {len(vendors)} vendors or voices in the two versions, not one")
    left = sum(r["channel"] == PHONE and r["error"] == UNSCORED for r in rows)
    if left:
        raise ValueError(f"{left} values on the phone line are not scored; run `natspeak bench panel` first")

    members = {n: {_row_key(r): r for r in read_jsonl(_folder(f) / "rows.jsonl")}
               for n, f in meta.get("panel", {}).items()}
    seats = {n: {r["language"] for r in m.values() if r["recogniser"]} for n, m in members.items()}
    values, seen = [], set()
    for r in rows:
        key = _row_key(r)
        scored = bool(r["recogniser"])
        if members:
            judges = {n: _answer(m.get(key)) for n, m in members.items() if r["language"] in seats[n]}
        else:
            judges = {r["recogniser"]: _answer(r)} if scored else {}
        if r["error"] == UNSCORED:
            continue
        seen.add((r["channel"], r["condition"], r["utterance_id"], r["span_index"]))
        values.append(Value(r["utterance_id"], r["span_index"], r["kind"], r["language"], r["condition"],
                            r["channel"], bool(r["correct"] and r["handled"]), judges))

    clips = load_clips(folder)
    alone: dict[tuple, Value] = {}
    for other in map(Path, judged):
        if load_meta(other)["run_id"] != meta["run_id"]:
            raise ValueError(f"{other} is not a copy of {folder}")
        mine = [r for r in read_jsonl(other / "rows.jsonl") if r["condition"] in VERSIONS]
        names = {r["recogniser"] for r in mine if r["recogniser"]}
        if len(names) != 1 or "panel" in names:
            raise ValueError(f"{other} should hold one recogniser's scores, not {sorted(names)}")
        name = names.pop()
        spoken_here = {r["language"] for r in mine if r["recogniser"]}
        clips |= load_clips(other)
        for r in mine:
            key = (r["channel"], r["condition"], r["utterance_id"], r["span_index"])
            if key in seen or r["language"] not in spoken_here:
                continue
            v = alone.setdefault(key, Value(r["utterance_id"], r["span_index"], r["kind"], r["language"],
                                            r["condition"], r["channel"], None))
            v.judges[name] = _answer(r)
    values += alone.values()

    ids = {v.line for v in values}
    source = source_lines(meta, clips, ids)
    lines = {i: x.model_dump(mode="json", exclude={"tags"}) for i, x in source.items()}
    lines |= {c["utterance_id"]: c["utterance"] for c in clips.values() if c["utterance_id"] in ids}
    if ids - lines.keys():  # no audio in any version, so no clip that carries the line
        raise ValueError(f"{sorted(ids - lines.keys())} have no clip and are not in {meta.get('data')}")
    names = list(dict.fromkeys(n for v in values for n in v.judges))
    records = {(t["utterance_id"], t["condition"]): t for t in read_jsonl(folder / "traces.jsonl")
               if t["condition"] in VERSIONS}
    return Run(folder, meta, vendors[0][0], any(r["simulated"] for r in rows), values, lines,
               {i: list(x.tags) for i, x in source.items()}, records, names)


# ---------------------------------------------------------------- the measures


def missing(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def _rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "percent": 100 * k / n if n else None, "lo": 100 * lo, "hi": 100 * hi}


def _both(at: Mapping[tuple[str, int], Mapping[str, Value]]) -> list[tuple[Value, Value]]:
    return [(v[VERSIONS[0]], v[VERSIONS[1]]) for v in at.values() if len(v) == 2]


def _compare(pairs: Iterable[tuple[Value, Value]], units: Mapping[str, str],
             heard: Callable[[Value], bool] = lambda v: bool(v.heard)) -> dict[str, Any]:
    d = error_difference((units[w.line], not heard(w), not heard(n)) for w, n in pairs)
    return _difference(d)


def _difference(d: Difference) -> dict[str, Any]:
    return {"n": d.n, "units": d.units, "as_written": _rate(d.written, d.n), "natural": _rate(d.natural, d.n),
            "points": d.points, "lo": 100 * d.lo, "hi": 100 * d.hi}


def _digits_only(pairs: Iterable[tuple[Value, Value]]) -> list[tuple[Value, Value]]:
    return [p for p in pairs if p[0].kind not in SOFT]


def headline(run: Run, units: Mapping[str, str], unit: str) -> dict[str, Any]:
    pairs = _digits_only(_both(run.at(PHONE)))
    if not pairs:
        return missing("the run does not hold both versions on the phone line")
    d = error_difference((units[w.line], not w.heard, not n.heard) for w, n in pairs)
    result = interval_result(d, rewritten_name(run.meta)) if one_interval_run(run.meta) else (
        "no verdict, a pilot run is judged by the rule in its own report")
    return _difference(d) | {"resampled": unit, "result": result}


def _formats(tags: Sequence[str]) -> dict[int, str]:
    found = [m for t in tags if (m := re.fullmatch(r"(\d+):(\w+):(\w+)", t))]
    return {int(m[1]): f"{m[2]} {m[3]}" for m in found}


def _tag(tags: Sequence[str], name: str) -> str | None:
    return next((t.partition(":")[2] for t in tags if t.startswith(f"{name}:")), None)


def splits(run: Run, units: Mapping[str, str]) -> dict[str, Any]:
    """The headline's rate for each kind, language, written format, voice and speed: for direction only."""
    pairs = _digits_only(_both(run.at(PHONE)))

    def by(key: Callable[[Value], str | None]) -> dict[str, Any]:
        groups: dict[str, list] = defaultdict(list)
        for p in pairs:
            if (k := key(p[0])) is not None:
                groups[k].append(p)
        return {k: _compare(groups[k], units) for k in sorted(groups)}

    def setting(name: str) -> Callable[[Value], str | None]:
        def of(v: Value) -> str | None:
            line = run.records.get((v.line, VERSIONS[0]), {}).get("line") or {}
            return None if line.get(name) is None else str(line[name])
        return of

    formats = {i: _formats(t) for i, t in run.tags.items()}
    out = {"kind": by(lambda v: v.kind), "language": by(lambda v: v.language),
           "kind and language": by(lambda v: f"{v.kind} {v.language}"),
           "written format": by(lambda v: formats.get(v.line, {}).get(v.span))}
    out["written format"] = out["written format"] or missing("the lines of this run carry no format tags")
    out["voice"] = by(setting("voice")) if run.meta.get("line_voices") else missing(
        "one voice spoke every line of this run")
    out["speed"] = by(setting("speed")) if run.meta.get("line_speeds") else missing(
        "no speed was set for the lines of this run")
    return out


def line_conditions(run: Run, units: Mapping[str, str]) -> dict[str, Any]:
    """Each line condition on its own: the panel where one sat, and each judge alone."""
    out: dict[str, Any] = {}
    for channel in CHANNELS:
        pairs = _digits_only(_both(run.at(channel)))
        if not pairs:
            out[channel] = missing("not in the run, or no judge has scored it")
            continue
        panel = [p for p in pairs if p[0].heard is not None and p[1].heard is not None]
        out[channel] = {
            "panel": _compare(panel, units) if panel else missing("no panel heard this line condition"),
            "judges": {
                name: _compare(mine, units, lambda v, name=name: v.judges[name].heard)
                for name in run.judge_names
                if (mine := [p for p in pairs if name in p[0].judges and name in p[1].judges])
            },
        }
    return out


def loss(run: Run) -> dict[str, Any]:
    """Error rate on each phone line less the clean one, on the same values, for the panel and each judge."""
    clean = run.at(CLEAN)
    if not clean:
        return missing("the clean line is not in the run, or no judge has scored it")
    out: dict[str, Any] = {}
    for channel in CHANNELS:
        if channel == CLEAN:
            continue
        here = run.at(channel)
        for name in ("panel", *run.judge_names):
            def heard(v: Value | None, name: str = name) -> bool | None:
                if v is None:
                    return None
                return v.heard if name == "panel" else v.judges[name].heard if name in v.judges else None

            for version in VERSIONS:
                both = [(a, b) for k, g in here.items()
                        if (g.get(version) and g[version].kind not in SOFT)
                        and (a := heard(clean.get(k, {}).get(version))) is not None
                        and (b := heard(g[version])) is not None]
                if both:
                    n = len(both)
                    a, b = (sum(not p[i] for p in both) for i in (0, 1))
                    out.setdefault(channel, {}).setdefault(name, {})[version] = {
                        "n": n, "clean": _rate(a, n), "here": _rate(b, n), "points": 100 * (b - a) / n}
    return out or missing("only the clean line has been scored")


def character_errors(run: Run) -> dict[str, Any]:
    """Characters wrong in phones and codes on the phone line, over characters sent."""
    phone = run.at(PHONE)
    out: dict[str, Any] = {}
    for kind in CHARACTER_KINDS:
        pairs = [p for p in _both(phone) if p[0].kind == kind]
        if not pairs:
            out[kind] = missing(f"no {kind} in both versions on the phone line")
            continue
        out[kind] = {}
        for i, version in enumerate(VERSIONS):
            sent = best = middle = 0
            judges: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for p in pairs:
                v, line = p[i], run.lines[p[i].line]
                want = _plain(kind, line["spans"][v.span]["value"])
                each = {}
                for name, a in v.judges.items():
                    if a.heard:
                        each[name] = 0
                    else:  # no answer, or nothing like the value: every character is lost
                        read = first_saying(kind, want, a.text or "", _others(line, v.span))
                        each[name] = len(want) if read is None else read.distance
                    judges[name][0] += each[name]
                    judges[name][1] += len(want)
                ordered = sorted(each.values()) or [len(want)]
                sent += len(want)
                best += ordered[0]
                middle += ordered[len(ordered) // 2]
            out[kind][version] = {
                "n": len(pairs), "characters": sent, "best_judge": 100 * best / sent,
                "middle_judge": 100 * middle / sent,
                "judges": {n: {"errors": k, "characters": m, "percent": 100 * k / m}
                           for n, (k, m) in judges.items()}}
    return out


def _settle(shown: Mapping[str, tuple[set[str], set[str]]]) -> tuple[set[str], set[str]]:
    """(faults of the value, those of them that rest on one judge) from (shows, cannot show) of each judge."""
    counted, one = set(), set()
    for fault in RANKED:
        votes = sum(fault in s for s, _ in shown.values())
        able = sum(fault not in b for _, b in shown.values())
        if votes >= 2 or (votes == 1 and able == 1):
            counted.add(fault)
            if votes == 1:
                one.add(fault)
    return counted, one


def faults(run: Run) -> dict[str, Any]:
    """Fault types on the phone line. A missed value has one primary fault; a fault that does not stop a value
    from being heard is counted apart."""
    strict = bool(run.meta.get("strict_match"))
    pairs = _both(run.at(PHONE))
    if not pairs:
        return missing("the run does not hold both versions on the phone line")
    out: dict[str, Any] = {"values": {}, "faults": {f: {} for f in RANKED}, "unsettled": {},
                           "reader_changed": 0, "examples": []}
    for i, version in enumerate(VERSIONS):
        primary, any_fault, single, still_heard = Counter(), Counter(), Counter(), Counter()
        applies: Counter = Counter()
        missed = 0
        for p in pairs:
            v, line = p[i], run.lines[p[i].line]
            shown, silent = {}, 0
            for name, a in v.judges.items():
                if a.text is None:
                    silent += 1
                    continue
                shown[name] = judge_faults(line, v.span, a.text, a.heard, strict)
                if not a.heard and E.match(v.kind, line["spans"][v.span]["value"], a.text, v.language,
                                           strict=strict).found:
                    out["reader_changed"] += 1
            counted, one = _settle(shown)
            for f in RANKED:
                known = f not in (OTHER_UNIT, NO_UNIT) or wanted_unit(line, v.span)
                applies[f] += bool(known) and (APPLIES[f] is None or v.kind in APPLIES[f])
            any_fault.update(counted)
            if v.heard:
                still_heard.update(counted)
                single.update(one)
                continue
            missed += 1
            first = next((f for f in RANKED if f in counted), None)
            if first is None or first in (AS_NUMBER, OTHER_LANGUAGE):
                if sum(any(f in s for f in DIGIT_FAULTS) for s, _ in shown.values()) >= 2:
                    first = DIGITS_DIFFER
            if first is None:
                made = run.records.get((v.line, version), {}).get("finished")
                first = NO_AUDIO if not made else UNANSWERED if silent >= 2 or not shown else UNSETTLED
            primary[first] += 1
            out["examples"].append({
                "line": v.line, "version": version, "kind": v.kind, "value": line["spans"][v.span]["value"],
                "fault": first, "read": {n: a.said for n, a in v.judges.items()}})
        out["values"][version] = {"n": len(pairs), "missed": missed}
        for f in RANKED:
            out["faults"][f][version] = {
                "primary": primary[f], "shown": any_fault[f], "heard": still_heard[f],
                "one_judge": single[f], "n": applies[f]}
        for f in (DIGITS_DIFFER, NO_AUDIO, UNANSWERED, UNSETTLED):
            out["unsettled"].setdefault(f, {})[version] = primary[f]
    return out


def length(run: Run) -> dict[str, Any]:
    """Seconds and words of each line in natural speech against as written."""
    phone = run.at(PHONE)
    whole = defaultdict(lambda: True)
    for g in phone.values():
        for v in g.values():
            whole[v.line] &= bool(v.heard)
    found = []
    for line in run.lines:
        a, b = (run.records.get((line, v)) for v in VERSIONS)
        if a and b and a["duration_s"] and b["duration_s"]:
            words = [len(_sent(r).split()) for r in (a, b)]
            found.append((line, a["duration_s"], b["duration_s"], *words))
    if not found:
        return missing("no line has audio in both versions")

    def summary(rows: list[tuple]) -> dict[str, Any]:
        return {"n": len(rows)} | {
            f"{what}_{how}": f([r[k] for r in rows])
            for what, how, k, f in (("seconds", "as_written", 1, statistics.fmean),
                                    ("seconds", "natural", 2, statistics.fmean),
                                    ("words", "as_written", 3, statistics.fmean),
                                    ("words", "natural", 4, statistics.fmean))
        } | {"seconds_ratio": statistics.median(r[2] / r[1] for r in rows),
             "words_ratio": statistics.median(r[4] / r[3] for r in rows)}

    heard = [r for r in found if r[0] in whole and whole[r[0]]]
    return {"every line": summary(found),
            "lines with every value heard in both versions": summary(heard) if heard else missing(
                "no line had every value heard in both versions on the phone line")}


def _sent(record: Mapping[str, Any]) -> str:
    trace = record["trace"]
    return trace["attempts"][trace["chosen"]]["plan"]["text"]


def rate(run: Run) -> dict[str, Any]:
    """Speaking rate over a heard value and the pause before it, where the run stored word times."""
    phone = run.at(PHONE)
    got: dict[str, dict[str, list[float]]] = defaultdict(lambda: {v: [] for v in VERSIONS})
    timed = Counter()
    for key, g in phone.items():
        if len(g) != 2 or not all(v.heard for v in g.values()):
            continue
        spans = {v: next((s for s in run.records.get((key[0], v), {}).get("spans", [])
                          if s["span_index"] == key[1]), {}) for v in VERSIONS}
        for v in VERSIONS:
            timed[v] += spans[v].get("rate") is not None
        for what in ("rate", "pause_before_ms"):
            if all(spans[v].get(what) is not None for v in VERSIONS):
                name = spans[VERSIONS[0]].get("rate_unit") if what == "rate" else "pause before, ms"
                for v in VERSIONS:
                    got[name][v].append(spans[v][what])
    if not got:
        return missing(
            "no word times are stored for both versions: the vendor returned none and the judges' "
            "transcripts hold text only. The offline segmenter would have to be run on the clean audio")
    return {name: {"n": len(v[VERSIONS[0]]), "as_written": statistics.median(v[VERSIONS[0]]),
                   "natural": statistics.median(v[VERSIONS[1]])} for name, v in sorted(got.items())}


def agreement(run: Run) -> dict[str, Any]:
    """Of the values the panel heard, how many only two of three judges wrote."""
    out = {}
    for version in VERSIONS:
        heard = [g[version] for g in run.at(PHONE).values() if version in g and g[version].heard]
        three = [v for v in heard if len(v.judges) == 3]
        if not three:
            return missing("no value was heard by a panel of three")
        out[version] = _rate(sum(sum(a.heard for a in v.judges.values()) == 2 for v in three), len(three))
    return out


def sayings(run: Run) -> dict[str, Any]:
    """Whether the two sayings of a repeated phone number or code read the same, on the phone line."""
    version = VERSIONS[1]
    counts: Counter = Counter()
    judges: dict[str, Counter] = defaultdict(Counter)
    unclear = 0
    by_line: dict[str, list[Value]] = defaultdict(list)
    for g in run.at(PHONE).values():
        if version in g and g[version].kind in CHARACTER_KINDS and (g[version].line, version) in run.records:
            by_line[g[version].line].append(g[version])
    for line_id, values in by_line.items():
        line, record = run.lines[line_id], run.records[line_id, version]
        order = repeated_spans(line, _sent(record)) if record["trace"] and record["finished"] else []
        if order is None:
            unclear += len(values)
        if not order:
            continue
        said = {n: two_sayings(line, order, a.text) for n, a in values[0].judges.items() if a.text}
        for v in values:
            votes = Counter(s[v.span] for s in said.values())
            for n, s in said.items():
                judges[n][s[v.span]] += 1
            able = [k for k in ("differ", "agree", "one saying not found") if votes[k] >= 2]
            counts[able[0] if able else "judges do not settle it"] += 1
    if not counts:
        return missing("no phone number or code is said twice in this run")
    return {"n": sum(counts.values()), "values": dict(counts), "unclear": unclear,
            "judges": {n: dict(c) for n, c in judges.items()}}


def forms(run: Run) -> dict[str, Any]:
    """Faults of form in values that were heard, on the phone line."""
    out: dict[str, Any] = {}
    for name, (where, test) in FORMS.items():
        cells = {}
        for version in VERSIONS:
            c: Counter = Counter()
            for g in run.at(PHONE).values():
                v = g.get(version)
                if v is None or not v.heard or not _form_applies(name, run.lines[v.line], v.span):
                    continue
                marks = [test(a.text, a.said) for a in v.judges.values() if a.heard and a.text and a.said]
                yes, no = marks.count(True), marks.count(False)
                able = yes + no
                c["n"] += 1
                c["fault" if yes >= 2 else "one judge" if yes == able == 1 else
                  "clean" if no >= 2 or no == able == 1 else "cannot tell"] += 1
            cells[version] = {k: c[k] for k in ("n", "fault", "one judge", "clean", "cannot tell")}
        out[name] = {"where": where} | (cells if any(c["n"] for c in cells.values()) else missing(
            f"no {where} were heard"))
    return out


def measure(run: Run) -> dict[str, Any]:
    units, unit = resample_units({v.line for v in run.values}, run.tags)
    soft = [p for p in _both(run.at(PHONE)) if p[0].kind in SOFT]
    return {
        "run_id": run.meta["run_id"], "folder": str(run.folder), "vendor": run.vendor,
        "data": run.meta.get("data", "data/bench"), "simulated": run.simulated,
        "judges": run.judge_names, "strict_match": bool(run.meta.get("strict_match")),
        "versions": {VERSIONS[0]: "as written", VERSIONS[1]: rewritten_name(run.meta)},
        "lines": len(run.lines), "lines_with_tags": len(run.tags), "resampled": unit,
        "headline": headline(run, units, unit),
        "names_and_addresses": _compare(soft, units) if soft else missing("no names or addresses"),
        "splits": splits(run, units), "line_conditions": line_conditions(run, units),
        "characters": character_errors(run), "faults": faults(run),
        "friction": {"length": length(run), "rate": rate(run), "agreement": agreement(run), "loss": loss(run),
                     "two_sayings": sayings(run), "forms": forms(run)},
    }


# ---------------------------------------------------------------- printing


def _gone(m: Any) -> bool:
    return isinstance(m, dict) and m.get("available") is False


def _na(m: Mapping[str, Any]) -> list[str]:
    return [f"Not available: {m['reason']}.", ""]


def _share(r: Mapping[str, Any]) -> str:
    return _with_ci(r["k"], r["n"])


def _points(d: Mapping[str, Any]) -> str:
    return f"{d['points']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]"


def headline_text(result: Mapping[str, Any]) -> str:
    h = result["headline"]
    if _gone(h):
        return f"Headline not available: {h['reason']}."
    name = result["versions"][VERSIONS[1]]
    return (f"Value error rate on the phone line, six kinds with digits, n = {h['n']}: as written "
            f"{_share(h['as_written'])}, {name} {_share(h['natural'])}. Difference {_points(h)} points, "
            f"over {h['units']} {h['resampled']}s: {h['result']}.")


def to_markdown(m: Mapping[str, Any]) -> str:
    a, b = (m["versions"][v] for v in VERSIONS)
    two = [a.capitalize(), b.capitalize()]
    unit = m["resampled"]
    lines = [f"# Failures and friction: {m['vendor']}, run {m['run_id']}", ""]
    if m["simulated"]:
        lines += ["**Simulated: the voice or the judge is made up. These numbers test the code and say "
                  "nothing about any vendor.**", ""]
    lines += [
        f"{m['lines']} lines of `{m['data']}`. Judges: {', '.join(m['judges']) or 'none'}. Matcher: "
        f"{'strict' if m['strict_match'] else 'lenient'}. Made by `scripts/eval_measures.py` from stored "
        "files.",
        "", "## Headline", "", headline_text(m), "",
        "A version is better if the 95% interval of the difference leaves out zero. "
        + ("The interval resamples whole sentences, because the lines made from one tend to fail together. "
           if unit == "sentence" else
           "The interval resamples whole lines, not sentences, because the lines carry no sentence tag. ")
        + "The intervals of single rates are Wilson's and take values as independent. Only the headline has "
        "a verdict; every other table is for direction.", ""]

    def compared(rows: Mapping[str, Mapping[str, Any]], first: str) -> list[str]:
        return _table([first, "N", *(f"{t}, not heard [95%]" for t in two), "Difference, points [95%]",
                       f"Different {unit}s"],
                      [[k, d["n"], _share(d["as_written"]), _share(d["natural"]), _points(d), d["units"]]
                       for k, d in rows.items()])

    lines += ["Names and addresses, apart:", ""]
    soft = m["names_and_addresses"]
    lines += _na(soft) if _gone(soft) else compared({"names and addresses": soft}, "Values")

    lines += ["## Where the errors are", "", "Phone line, six kinds with digits.", ""]
    for name, rows in m["splits"].items():
        lines += [f"### By {name}", "", *(_na(rows) if _gone(rows) else compared(rows, name.capitalize()))]

    lines += ["## Each line condition", "",
              "Six kinds with digits. A judge alone hears its own languages only.", ""]
    rows, absent = {}, []
    for channel, c in m["line_conditions"].items():
        if _gone(c):
            absent.append(f"- {CHANNELS[channel]}: not available: {c['reason']}.")
            continue
        if not _gone(c["panel"]):
            rows[f"{CHANNELS[channel]}, panel"] = c["panel"]
        rows |= {f"{CHANNELS[channel]}, {n} alone": d for n, d in c["judges"].items()}
    lines += [*(compared(rows, "Line and judge") if rows else []), *absent, ""]

    lines += ["## Failures", "", "### Characters wrong in phones and codes", "",
              "Phone line. Characters dropped, added or changed, over characters sent; two swapped "
              "neighbours are two. A judge that wrote nothing like the value, or gave no answer, lost every "
              "character.", ""]
    table = []
    for kind, per in m["characters"].items():
        if _gone(per):
            lines += _na(per)
            continue
        for v, d in per.items():
            each = "; ".join(f"{n} {x['percent']:.1f}% ({x['errors']}/{x['characters']})"
                             for n, x in d["judges"].items())
            table.append([kind, m["versions"][v], d["n"], d["characters"], f"{d['middle_judge']:.1f}%",
                          f"{d['best_judge']:.1f}%", each])
    if table:
        lines += _table(["Kind", "Version", "Values", "Characters sent", "Middle judge", "Best judge",
                         "Each judge"], table)

    lines += ["### Fault types", ""]
    f = m["faults"]
    if _gone(f):
        lines += _na(f)
    else:
        lines += ["Phone line, all eight kinds, read from the transcripts by rule. A fault counts when two "
                  f"judges show it, or when only one judge is able to (marked). {RANKING}", ""]
        table = []
        for name, per in f["faults"].items():
            cells = [per[v] for v in VERSIONS]
            if any(c["n"] for c in cells):
                table.append([name, cells[0]["n"], *(c["primary"] for c in cells), *(
                    f"{c['heard']}" + (f" ({c['one_judge']} of them by one judge)" if c["one_judge"] else "")
                    for c in cells)])
        for name, per in f["unsettled"].items():
            table.append([name, "", *(per[v] for v in VERSIONS), "", ""])
        table.append(["all missed values", f["values"][VERSIONS[0]]["n"],
                      *(f["values"][v]["missed"] for v in VERSIONS), "", ""])
        lines += _table(["Fault", "Values it can happen to", *(f"{t}: missed values" for t in two),
                         *(f"{t}: heard all the same" for t in two)], table)
        if f["reader_changed"]:
            lines += [f"The matcher now finds {f['reader_changed']} single-judge misses that were stored as "
                      "misses. The stored verdicts were kept.", ""]

    fr = m["friction"]
    lines += ["## Friction: the value was heard, at a cost", "", "### Length", ""]
    if _gone(fr["length"]):
        lines += _na(fr["length"])
    else:
        table = []
        for name, d in fr["length"].items():
            if _gone(d):
                lines += _na(d)
                continue
            table.append([name, d["n"], f"{d['seconds_as_written']:.1f}", f"{d['seconds_natural']:.1f}",
                          f"{d['seconds_ratio']:.2f}", f"{d['words_as_written']:.1f}",
                          f"{d['words_natural']:.1f}", f"{d['words_ratio']:.2f}"])
        lines += _table(
            ["Lines", "N", f"Seconds, {a} (mean)", f"Seconds, {b} (mean)", "Times as long (median)",
             f"Words, {a} (mean)", f"Words, {b} (mean)", "Times the words (median)"], table)

    lines += ["### Speaking rate over the value", ""]
    if _gone(fr["rate"]):
        lines += _na(fr["rate"])
    else:
        lines += ["Values heard in both versions, from the word times stored with the clean clip.", "",
                  *_table(["Measure", "Values", f"{two[0]} (median)", f"{two[1]} (median)"],
                          [[k, d["n"], f"{d['as_written']:.2f}", f"{d['natural']:.2f}"]
                           for k, d in fr["rate"].items()])]

    lines += ["### Thin agreement", ""]
    if _gone(fr["agreement"]):
        lines += _na(fr["agreement"])
    else:
        lines += ["Of the values the panel heard, the share that two judges wrote and the third did not.", "",
                  *_table(["Version", "Two of three [95%]"],
                          [[m["versions"][v], _share(d)] for v, d in fr["agreement"].items()])]

    lines += ["### Loss from the clean line", ""]
    if _gone(fr["loss"]):
        lines += _na(fr["loss"])
    else:
        lines += ["Error rate on the same values, six kinds with digits.", "", *_table(
            ["Line", "Scored by", "Version", "N", "Clean", "Here", "Points lost"],
            [[CHANNELS[c], n, m["versions"][v], d["n"], f"{d['clean']['percent']:.1f}%",
              f"{d['here']['percent']:.1f}%", f"{d['points']:+.1f}"]
             for c, per in fr["loss"].items() for n, vs in per.items() for v, d in vs.items()])]

    lines += ["### The two sayings of a repeated value", ""]
    s = fr["two_sayings"]
    if _gone(s):
        lines += _na(s)
    else:
        states = ["agree", "differ", "one saying not found"]
        lines += [f"{s['n']} phone numbers and codes said twice ({b}), phone line. Two judges must say the "
                  "same.", "",
                  *_table(["", *states, "not settled"], [
                      ["value", *(s["values"].get(k, 0) for k in states),
                       s["values"].get("judges do not settle it", 0)],
                      *([n, *(c.get(k, 0) for k in states), c.get("cannot tell", 0)]
                        for n, c in s["judges"].items())])]
        if s["unclear"]:
            lines += [f"{s['unclear']} more left out: the text does not show which value is repeated.", ""]

    lines += ["### Faults of form", "",
              "Values the panel heard, phone line. Two judges must show it; where only one is able to, it is "
              "counted apart. Cells: fault / by one judge / clean / cannot tell.", ""]
    table = []
    for name, d in fr["forms"].items():
        cells = ["not available: " + d["reason"]] * 2 if _gone(d) else [
            " / ".join(str(d[v][k]) for k in ("fault", "one judge", "clean", "cannot tell"))
            + f" (n = {d[v]['n']})" for v in VERSIONS]
        table.append([name, d["where"], *cells])
    lines += _table(["Fault", "Counted over", *two], table)

    lines += ["## Limits", "",
              "- A judge is a recogniser. Its own mistakes are in every count here.",
              "- Judges that write figures hide how a number was said: those are the \"cannot tell\" cells.",
              "- Nothing here was heard by a person.", ""]
    return "\n".join(lines)
