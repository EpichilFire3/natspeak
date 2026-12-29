"""Style v2: how a person dictates a value, from one listener's notes (out/check/listener-2026-12-25.md).

Style v1 is `text.spoken.variants`, which this module leaves alone. `natspeak.adapt.policy` picks one of the
two by its `style` option. What v2 does differently:

- Codes and phone numbers are grouped as the application wrote them: at its spaces and hyphens. The rules
  for a value written with no gap are in `layout`.
- Rupees and paise are two groups. Paise is one number, never digit by digit.
- Halves and quarters have their own words in hi, mr and gu; English says "four and a half hours".
- Every other way to say a value (after a recogniser's miss) keeps the same written gaps.

Not a native speaker's work: every entry of HALVES needs native review.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal

from . import spoken

NEEDS_NATIVE_REVIEW = True

# The break between groups, and the shorter one inside a long written group. On Sarvam bulbul:v4-flash a comma
# draws about 0.2 s, no longer than the silences the voice leaves between single slow digits, so groups cut by
# commas alone are not heard as groups. A line break after it draws 0.5 to 0.8 s (4 old benchmark lines).
GAP, INNER = ",\n", ", "
MAX_GROUP = 4  # characters of a code said in one go; a written phone group may hold 5
MAX_PHONE_GROUP = 5
PLATE = re.compile(r"([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})")  # KA03ZT9090


@dataclass(frozen=True)
class Half:
    """The words around a whole number N. `half` is joined to N in Marathi (साडेतीन)."""

    one_half: str  # 1.5
    two_half: str  # 2.5
    half: str  # N.5, N from 3
    quarter: str  # N.25; alone it is 1.25
    less: str  # N.75, said with N + 1
    joined: bool = False
    needs_native_review: bool = True


HALVES = {
    "hi": Half("डेढ़", "ढाई", "साढ़े", "सवा", "पौने"),
    "mr": Half("दीड", "अडीच", "साडे", "सव्वा", "पावणे", joined=True),
    "gu": Half("દોઢ", "અઢી", "સાડા", "સવા", "પોણા"),
}
EN_DURATIONS = ("hour", "hours", "day", "days", "week", "weeks", "month", "months", "year", "years",
                "minute", "minutes")  # fmt: skip


@dataclass(frozen=True)
class Form:
    """One way to say a value. `groups` are offsets into `text`; `sizes` the characters in each, or None."""

    text: str
    groups: list[tuple[int, int]]
    sizes: list[int] | None = None


# ---------------------------------------------------------------- groups of codes and phone numbers


def _split(n: int, most: int) -> list[int]:
    """`n` characters in groups of `most` or fewer, none of them a single one (unless n is 1)."""
    if n <= most:
        return [n]
    count = -(-n // 3)
    if n % 3 == 1:  # 3s would leave one over: the last group takes it (3, 4)
        return [3] * (count - 2) + [4]
    return [3] * (n // 3) + ([2] if n % 3 else [])


def _runs(part: str) -> list[int]:
    """A code written with no gap: cut where letters meet digits, long runs cut again, no character alone.

    REF66129 is REF, 661, 29. Neighbouring single characters make a group (KE2F2L0077 is KE, 2F2L, 0077), and
    one with no single neighbour joins the group after it, else the one before.
    """
    if m := PLATE.fullmatch(part):
        return [len(g) for g in m.groups()]
    stretches: list[int] = []  # lengths of runs, single characters in a row taken as one run
    single = False
    for run in re.findall(r"[A-Z]+|\d+", part):
        if len(run) == 1 and single:
            stretches[-1] += 1
        else:
            stretches.append(len(run))
        single = len(run) == 1
    out: list[int] = []
    alone = 0
    for n in stretches:
        if n == 1:
            alone = 1
            continue
        first, *rest = _split(n, MAX_GROUP)
        out += [first + alone, *rest]
        alone = 0
    if alone:
        if not out:
            return [1]
        out[-1] += 1
    return out


def written_parts(surface: str) -> list[str]:
    """Letters and digits between the written spaces, hyphens and other marks, digits in ASCII."""
    clean = "".join(
        str(unicodedata.digit(c)) if c.isdigit() else c.upper() if c.isalnum() else " " for c in surface
    )
    return clean.split()


def layout(kind: str, value: str, surface: str = "") -> list[list[int]]:
    """Group sizes: the long break goes between lists, the short one inside a list.

    With written gaps the parts are the writer's: `KA 03 ZT 9090` is 2, 2, 2, 4 and `91234 50078` is 5, 5. A
    part over 4 characters (5 in a phone number) is cut again inside. A lone last character joins the part
    before it, and characters spelled out one by one ("A B C") make one part. With no written gap a number
    plate is 2, 2, 2, 4, other codes go by `_runs`, and phone numbers keep the older rule (3, 3, 4):
    every group is then a list of its own.
    """
    said = "".join(c for c in value.upper() if c.isalnum())
    if not said:
        return []
    parts = written_parts(surface)
    if "".join(parts) != said:
        parts = [said]
    if len(parts) > 1 and all(len(p) == 1 for p in parts):
        parts = [said]
    if len(parts) > 1 and len(parts[-1]) == 1:
        parts[-2:] = ["".join(parts[-2:])]
    if len(parts) > 1:
        return [_split(len(p), MAX_PHONE_GROUP) if str(kind) == "phone" else _runs(p) for p in parts]
    if str(kind) == "code":
        return [[n] for n in _runs(said)]
    if len(said) == 12 and said.startswith("91"):
        return [[2], [3], [3], [4]]
    head = [4] if len(said) > 8 and said.startswith(("1800", "1860")) else []
    return [[n] for n in head + _split(len(said) - sum(head), 3)]


def _smaller(parts: list[list[int]]) -> list[list[int]]:
    """The same written gaps with every group of 4 or more halved: for a second try."""
    return [[k for n in part for k in ([n // 2, n - n // 2] if n >= 4 else [n])] for part in parts]


def _dictated(value: str, language: str, parts: list[list[int]], english: bool = False) -> Form:
    words = spoken.digits(value, language, [1] * len(value), english).split(", ")
    text, groups, at = "", [], 0
    for part in parts:
        for j, n in enumerate(part):
            text += "" if not text else INNER if j else GAP
            group = " ".join(words[at : at + n])
            groups.append((len(text), len(text) + len(group)))
            text += group
            at += n
    return Form(text, groups, [n for part in parts for n in part])


# ---------------------------------------------------------------- halves and quarters


def half_words(value: str | Decimal, language: str) -> str | None:
    """1.25 to 99.75 in halves and quarters ("साढ़े चार"), or None where the language has no such word."""
    words = HALVES.get(spoken.lang_code(language))
    exact = Decimal(str(value))
    whole = int(exact)
    if words is None or not 1 <= whole < 99:
        return None

    def say(n: int) -> str:
        return spoken.cardinal(n, language)

    match str((exact - whole).normalize()):
        case "0.5":
            if whole <= 2:
                return words.one_half if whole == 1 else words.two_half
            return f"{words.half}{'' if words.joined else ' '}{say(whole)}"
        case "0.25":
            return words.quarter if whole == 1 else f"{words.quarter} {say(whole)}"
        case "0.75":
            return f"{words.less} {say(whole + 1)}"
    return None


def _quantity(value: str, language: str, after: str) -> str | None:
    if spoken.lang_code(language) != "en":
        return half_words(value, language)
    unit = re.match(r"\s+([A-Za-z]+)", after)
    exact = Decimal(value)
    if exact < 1 or exact % 1 != Decimal("0.5") or not unit or unit[1].lower() not in EN_DURATIONS:
        return None
    return f"{spoken.cardinal(int(exact), language)} and a half"


def _amount(value: str, language: str, style: str = "words") -> Form:
    """Rupees, a break, paise. A round lakh or crore figure ending .25, .5 or .75 takes its half word."""
    exact = Decimal(value.replace(",", ""))
    rupees = int(exact)
    if exact == rupees:
        words = spoken.WORDS[spoken.lang_code(language)]
        for size, key in ((10**7, "crore"), (10**5, "lakh")):
            if style == "words" and rupees >= size:
                half = half_words(exact / size, language)
                if half:
                    text = f"{half} {words[key]} {words['₹']}"
                    return Form(text, [(0, len(text))])
                break
    if exact == rupees or not rupees:
        text = spoken.amount(value, language, style=style)
        return Form(text, [(0, len(text))])
    head = spoken.amount(rupees, language, style=style)
    tail = spoken.amount(exact - rupees, language, style="english" if style == "english" else "words")
    if style == "english" or spoken.lang_code(language) == "en":
        tail = f"and {tail}"
    text = f"{head}{INNER}{tail}"
    return Form(text, [(0, len(head)), (len(text) - len(tail), len(text))])


def _by_comma(text: str) -> Form:
    groups = [m.span() for m in re.finditer(r"[^,\s][^,]*", text)]
    return Form(text, groups)


# ---------------------------------------------------------------- every way to say a value


def forms(kind: str, value: str, language: str, surface: str = "", after: str = "") -> list[Form]:
    """The ways to say a value, first choice first, none twice.

    `surface` is the value as the application wrote it, `after` the text that follows it. Every form of a
    phone number or code keeps the written gaps and is said one character at a time, never "double eight".
    """
    kind, lang = str(kind), spoken.lang_code(language)
    if kind in ("phone", "code"):
        parts = layout(kind, value, surface)
        out = [_dictated(value, language, parts), _dictated(value, language, _smaller(parts))]
        if lang != "en":
            out.append(_dictated(value, language, parts, english=True))
    elif kind == "amount":
        out = [_amount(value, language)]
        if lang != "en":
            out += [_amount(value, language, "separated"), _amount(value, language, "english")]
        else:
            out.append(_amount(value, language, "separated"))
    elif kind == "date":
        out = [_by_comma(text) for text, _ in spoken.variants(kind, value, language)]
    else:
        said = [text for text, _ in spoken.variants(kind, value, language)]
        if kind == "quantity" and (half := _quantity(value, language, after)):
            said.insert(0, half)
        elif kind == "time" and lang != "en" and value[-2:] in ("15", "30", "45"):
            said.insert(0, spoken.clock(value, language, style="colloquial"))
        out = [_by_comma(text) if kind == "address" else Form(text, []) for text in said]
    seen: set[str] = set()
    return [f for f in out if not (f.text in seen or seen.add(f.text))]
