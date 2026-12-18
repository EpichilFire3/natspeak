"""Read and write Praat TextGrid files (long text format, UTF-8) with words, syllables and nuclei tiers."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

from voice_ai.contracts import SyllableSpan, Timing, WordSpan


def _quote(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def _tier(spans: list[tuple[float, float, str]], duration: float) -> list[tuple[float, float, str]]:
    """Fill the gaps with empty intervals: Praat needs a tier to cover the whole file."""
    out, now = [], 0.0
    for a, b, label in spans:
        a = max(a, now)
        if b <= a:
            warnings.warn(f"left out {label!r}: it has no length at {a:.4f} s", stacklevel=3)
            continue
        if a > now:
            out.append((now, a, ""))
        out.append((a, b, label))
        now = b
    if now < duration:
        out.append((now, duration, ""))
    return out


def write_textgrid(timing: Timing, path: str | Path, duration_s: float) -> None:
    """Write the timing. The duration grows to the last span's end if it is too short."""
    ends = [w.end for w in timing.words] + [s.end for s in timing.syllables]
    duration = max([duration_s, *ends])
    tiers = {
        "words": [(w.start, w.end, w.text) for w in timing.words],
        "syllables": [(s.start, s.end, s.akshara) for s in timing.syllables],
        "nuclei": [(s.nucleus_start, s.nucleus_end, s.akshara) for s in timing.syllables],
    }
    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "xmin = 0",
        f"xmax = {duration!r}",
        "tiers? <exists>",
        f"size = {len(tiers)}",
        "item []:",
    ]
    for i, (name, spans) in enumerate(tiers.items(), 1):
        rows = _tier(spans, duration)
        lines += [
            f"    item [{i}]:",
            '        class = "IntervalTier"',
            f"        name = {_quote(name)}",
            "        xmin = 0",
            f"        xmax = {duration!r}",
            f"        intervals: size = {len(rows)}",
        ]
        for j, (a, b, label) in enumerate(rows, 1):
            lines += [
                f"        intervals [{j}]:",
                f"            xmin = {float(a)!r}",
                f"            xmax = {float(b)!r}",
                f"            text = {_quote(label)}",
            ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):  # Praat saves UTF-16 when it chooses to
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def read_textgrid(path: str | Path) -> Timing:
    """Read a TextGrid, including one corrected by hand in Praat.

    Only the words tier is required. Character offsets are not stored in a TextGrid: they are
    rebuilt as if the words were joined with single spaces.
    """
    text = _decode(Path(path).read_bytes())
    tiers: dict[str, list[tuple[float, float, str]]] = {}
    for block in re.split(r"item \[\d+\]:", text)[1:]:
        name = re.search(r'name = "((?:[^"]|"")*)"', block)
        rows = re.findall(r'xmin = (\S+)\s+xmax = (\S+)\s+text = "((?:[^"]|"")*)"', block)
        if name:
            tiers[name[1]] = [(float(a), float(b), t.replace('""', '"').strip()) for a, b, t in rows]
    if "words" not in tiers:
        raise ValueError(f"{path} has no 'words' tier")
    words, pos = [], 0
    for a, b, label in tiers["words"]:
        if label:
            words.append(WordSpan(text=label, char_start=pos, char_end=pos + len(label), start=a, end=b))
            pos += len(label) + 1
    nuclei = [r for r in tiers.get("nuclei", []) if r[2]]
    syls = []
    for a, b, label in tiers.get("syllables", []):
        if not label or not words:
            continue
        mid = (a + b) / 2
        word = min(range(len(words)), key=lambda i: max(words[i].start - mid, mid - words[i].end, 0.0))
        core = next(((x, y) for x, y, _ in nuclei if a - 1e-6 <= (x + y) / 2 <= b + 1e-6), (a, b))
        syls.append(
            SyllableSpan(
                akshara=label, word_index=word, start=a, end=b, nucleus_start=core[0], nucleus_end=core[1]
            )
        )
    return Timing(words=words, syllables=syls, source="textgrid")
