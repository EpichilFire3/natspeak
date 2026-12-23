r"""Markup v1: parse prosody tags out of text, and render them back.

Tags: ``[pause 600ms]``, ``//``, ``*word*``, ``{pitch +3st}..{/pitch}``, ``{rate 0.85}..{/rate}``.
A backslash escapes a literal ``* / [ ] { } \``. A single ``/`` is plain text (24/7).

Spacing: whitespace doubled up by removing a tag is dropped, as is a space a tag leaves before closing
punctuation. Spans never start or end on whitespace, and a point tag sits at the end of the word before it.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from voice_ai.contracts import MarkupDoc, Tag, TagKind

_ESCAPABLE = "*/[]{}\\"
_CLOSING_PUNCT = ",.!?;:।॥…)"
_NUM = r"[+\-−]?(?:\d+(?:\.\d*)?|\.\d+)"
_TAG = re.compile(r"\[[^\[\]{}]*\]|\{[^\[\]{}]*\}")
_PAUSE = re.compile(rf"\[\s*pause\s+({_NUM})\s*(ms|s)\s*\]")
_PITCH = re.compile(rf"\{{\s*pitch\s+({_NUM})\s*(?:st)?\s*\}}")
_RATE = re.compile(rf"\{{\s*rate\s+({_NUM})\s*x?\s*\}}")
_CLOSE = re.compile(r"\{\s*/\s*(pitch|rate)\s*\}")

MAX_PAUSE_MS = 10_000.0
MAX_PITCH_ST = 24.0
RATE_RANGE = (0.25, 4.0)


class MarkupError(ValueError):
    """Invalid markup. `position` is a character index into the marked-up input."""

    def __init__(self, message: str, position: int):
        super().__init__(f"{message} (at character {position})")
        self.message = message
        self.position = position


def _is_word(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"


def _number(m: re.Match[str]) -> float:
    return float(m.group(1).replace("−", "-"))


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.plain: list[str] = []
        self.done: list[list] = []  # [kind, start, end, value, input position]
        self.open: dict[TagKind, list] = {}
        self.after_tag = False
        self.after_phrase = False
        self.space_after_tag = False

    def _pop_spaces(self) -> None:
        while self.plain and self.plain[-1].isspace():
            self.plain.pop()
        n = len(self.plain)
        for t in [*self.done, *self.open.values()]:
            t[1], t[2] = min(t[1], n), min(t[2], n)

    def char(self, ch: str) -> None:
        prev = self.plain[-1] if self.plain else " "
        if self.after_tag:
            if ch.isspace() and prev.isspace():
                if ch == "\n" and self.plain:  # keep the line break rather than the space
                    self.plain[-1] = ch
                return
            if ch in _CLOSING_PUNCT and prev.isspace():
                self._pop_spaces()
            elif self.after_phrase and _is_word(prev) and _is_word(ch):
                self.plain.append(" ")  # "a//b" is two words
        elif self.space_after_tag and ch in _CLOSING_PUNCT:
            self._pop_spaces()  # the same space, written after the tag instead of before it
        self.space_after_tag = ch.isspace() and (self.after_tag or self.space_after_tag)
        self.plain.append(ch)
        self.after_tag = self.after_phrase = False

    def point(self, kind: TagKind, value: float | None, pos: int) -> None:
        n = len(self.plain)
        self.done.append([kind, n, n, value, pos])

    def start(self, kind: TagKind, value: float | None, pos: int) -> None:
        if kind in self.open:
            raise MarkupError(f"{kind} tags cannot be nested", pos)
        n = len(self.plain)
        self.open[kind] = [kind, n, n, value, pos]

    def stop(self, kind: TagKind, pos: int) -> None:
        tag = self.open.pop(kind, None)
        if tag is None:
            raise MarkupError(f"{{/{kind}}} without an opening {{{kind}}}", pos)
        tag[2] = len(self.plain)
        if not "".join(self.plain[tag[1] : tag[2]]).strip():
            raise MarkupError(f"empty {kind} span", tag[4])
        self.done.append(tag)

    def bracket(self, i: int) -> int:
        m = _TAG.match(self.text, i)
        if m is None:
            raise MarkupError(f"unclosed '{self.text[i]}' (write \\{self.text[i]} for a literal one)", i)
        raw = m.group()
        if p := _PAUSE.fullmatch(raw):
            ms = _number(p) * (1000.0 if p.group(2) == "s" else 1.0)
            if not 0 < ms <= MAX_PAUSE_MS:
                raise MarkupError(f"pause must be above 0 and at most {MAX_PAUSE_MS:g} ms", i + p.start(1))
            self.point(TagKind.pause, ms, i)
        elif p := _PITCH.fullmatch(raw):
            st = _number(p)
            if abs(st) > MAX_PITCH_ST:
                raise MarkupError(f"pitch must be within ±{MAX_PITCH_ST:g} semitones", i + p.start(1))
            self.start(TagKind.pitch, st, i)
        elif p := _RATE.fullmatch(raw):
            rate = _number(p)
            if not RATE_RANGE[0] <= rate <= RATE_RANGE[1]:
                raise MarkupError(f"rate must be {RATE_RANGE[0]:g} to {RATE_RANGE[1]:g}", i + p.start(1))
            self.start(TagKind.rate, rate, i)
        elif p := _CLOSE.fullmatch(raw):
            self.stop(TagKind(p.group(1)), i)
        else:
            name = re.match(r"[\[{]\s*(pause|pitch|rate)\b\s*", raw)
            if name:
                raise MarkupError(f"bad value in {name.group(1)} tag {raw!r}", i + name.end())
            raise MarkupError(f"unknown tag {raw!r} (write \\{raw[0]} for a literal one)", i)
        return m.end()

    def parse(self) -> MarkupDoc:
        text, i = self.text, 0
        while i < len(text):
            ch = text[i]
            if ch == "\\" and text[i + 1 : i + 2] and text[i + 1] in _ESCAPABLE:
                self.char(text[i + 1])
                i += 2
                continue
            if ch in "[{":
                i = self.bracket(i)
            elif text.startswith("//", i):
                self.point(TagKind.phrase, None, i)
                self.after_phrase = True
                i += 2
            elif ch == "*":
                if TagKind.emphasis in self.open:
                    self.stop(TagKind.emphasis, i)
                elif not text[i + 1 : i + 2].strip():
                    raise MarkupError("stray '*' (write \\* for a literal one)", i)
                else:
                    self.start(TagKind.emphasis, None, i)
                i += 1
            else:
                self.char(ch)
                i += 1
                continue
            self.after_tag, self.space_after_tag = True, False
        if self.open:
            first = min(self.open.values(), key=lambda t: t[4])
            raise MarkupError(f"unclosed {first[0]} tag", first[4])
        if self.after_tag and self.plain and self.plain[-1].isspace():
            self._pop_spaces()
        return MarkupDoc(plain_text="".join(self.plain), tags=self._tags())

    def _tags(self) -> list[Tag]:
        tags = []
        for kind, start, end, value, pos in self.done:
            if kind in (TagKind.pause, TagKind.phrase):
                at = start
                while at > 0 and self.plain[at - 1].isspace():
                    at -= 1
                if at == 0:  # nothing spoken before it: stay next to the first word
                    at = start
                start = end = at
            else:
                while start < end and self.plain[start].isspace():
                    start += 1
                while end > start and self.plain[end - 1].isspace():
                    end -= 1
                if start == end:
                    raise MarkupError(f"empty {kind} span", pos)
            tags.append(Tag(kind=kind, char_start=start, char_end=end, value=value))
        return sorted(tags, key=lambda t: (t.char_start, t.char_end, t.kind.value, t.value or 0.0))


def parse(text: str) -> MarkupDoc:
    """Split marked-up text into plain text and tags. Raises MarkupError."""
    return _Parser(text).parse()


def _fmt(value: float | None) -> str:
    return np.format_float_positional(value or 0.0, trim="-")


def _opening(tag: Tag) -> str:
    if tag.kind is TagKind.pause:
        return f"[pause {_fmt(tag.value)}ms]"
    if tag.kind is TagKind.phrase:
        return "//"
    if tag.kind is TagKind.emphasis:
        return "*"
    if tag.kind is TagKind.pitch:
        return f"{{pitch {'+' if (tag.value or 0) >= 0 else ''}{_fmt(tag.value)}st}}"
    return f"{{rate {_fmt(tag.value)}}}"


def render(doc: MarkupDoc) -> str:
    """Write a MarkupDoc as marked-up text. parse(render(parse(x))) == parse(x)."""
    plain = doc.plain_text
    closes: dict[int, str] = {}
    points: dict[int, str] = {}
    opens: dict[int, str] = {}
    for tag in doc.tags:
        if tag.kind in (TagKind.pause, TagKind.phrase):
            points[tag.char_start] = points.get(tag.char_start, "") + _opening(tag)
            continue
        opens[tag.char_start] = opens.get(tag.char_start, "") + _opening(tag)
        end = "*" if tag.kind is TagKind.emphasis else f"{{/{tag.kind}}}"
        closes[tag.char_end] = closes.get(tag.char_end, "") + end
    out = []
    for i in range(len(plain) + 1):
        out += [closes.get(i, ""), points.get(i, ""), opens.get(i, "")]
        if i == len(plain):
            break
        ch = plain[i]
        slash_risk = ch == "/" and (
            "/" in (plain[i - 1 : i], plain[i + 1 : i + 2]) or i in points or i + 1 in points
        )
        out.append("\\" + ch if ch in "*[]{}\\" or slash_risk else ch)
    return "".join(out)
