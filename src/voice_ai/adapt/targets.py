"""How slowly and with what pauses each kind of critical span should be said.

Starting values are in config/adapt_targets.yaml and are labelled `assumed`. When
data/norms/human_norms.json exists, the number-word kinds take their rate and pauses from it and are labelled
`measured`, which lets a missed target fail an attempt. That holds only for the plain `phone` context: the
context multipliers are guesses, so an adjusted target is `assumed` again.
"""

from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

from voice_ai.contracts import Language, SpanKind

from .models import Channel, ListenerContext, SpanTarget, group_sizes

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "config" / "adapt_targets.yaml"
NORMS_PATH = ROOT / "data" / "norms" / "human_norms.json"


@lru_cache
def config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def units_in(value: str) -> int:
    """Digits or characters of a phone number or code."""
    return sum(c.isalnum() for c in value)


def _printed_parts(surface: str) -> list[str]:
    """The runs of letters and digits the application wrote, between its spaces, hyphens and dots."""
    cleaned = "".join(
        str(unicodedata.digit(c)) if c.isdigit() else c.upper() if c.isalnum() else " " for c in surface
    )
    return cleaned.split()


def digit_groups(kind: SpanKind, value: str, surface: str | None = None) -> list[int]:
    """Group sizes for a phone number or code; `surface` is the span as the application printed it.

    Printed parts are not cut across: up to 4 characters stay one group (short neighbours share one),
    longer ones are split by `group_sizes`. The exception is a 10-digit Indian mobile number, with or
    without +91, which is read 3-3-4 however it was printed (the design's rule).
    """
    said = "".join(c for c in value.upper() if c.isalnum())
    n = len(said)
    if not n:
        return []
    if kind is SpanKind.phone:
        if n == 10 and said[0] in "6789":
            return group_sizes(n)
        if n == 12 and said.startswith("91") and said[2] in "6789":
            return [2, *group_sizes(10)]
    parts = _printed_parts(surface or "")
    if "".join(parts) != said:
        parts = []
    # A part of 1 or 2 characters joins what is before it, up to 4: "KA 03" or a spelled-out "A B C".
    merged: list[str] = []
    for part in parts:
        if merged and len(part) <= 2 and len(merged[-1]) + len(part) <= 4:
            merged[-1] += part
        else:
            merged.append(part)
    if len(merged) > 1:
        return [size for p in merged for size in ([len(p)] if len(p) <= 4 else group_sizes(len(p)))]
    if kind is SpanKind.phone and n > 4 and said.startswith(("1800", "1860")):
        return [4, *group_sizes(n - 4)]
    return group_sizes(n)


def _norm(kind: str, language: str) -> tuple[float, int, str] | None:
    """(max rate in syllables/s, pause in ms, source) from the human norms, or None."""
    cfg = config()["norms"]
    if kind not in cfg["kinds"] or not NORMS_PATH.exists():
        return None
    data = json.loads(NORMS_PATH.read_text(encoding="utf-8")).get("languages", {}).get(language)
    if not data:
        return None
    rp, pp, min_n = cfg["rate_percentile"], cfg["pause_percentile"], cfg["min_n"]
    comma = data.get("pause_after_comma", {}).get("when_paused_ms", {})
    # Numbers written as words and as digits were both read aloud as words: take the larger sample.
    rates = [n.get("rate_syl_per_s", {}) for n in data.get("numbers", {}).values()]
    rate = max(rates, key=lambda d: d.get("n", 0), default={})
    if rate.get("n", 0) < min_n or comma.get("n", 0) < min_n or not rate.get(rp) or comma.get(pp) is None:
        return None
    source = (
        f"data/norms/human_norms.json {language}: number-word rate {rp} (n={rate['n']}), "
        f"comma pause {pp} of pauses made (n={comma['n']}). Readers of encyclopedic text (FLEURS), not "
        "call-centre speech; the pause length is measured, that one belongs here is assumed"
    )
    return float(rate[rp]), round(comma[pp]), source


def target_for(
    kind: SpanKind | str,
    value: str,
    language: Language,
    context: ListenerContext,
    surface: str | None = None,
) -> SpanTarget:
    """The target for one span. `value` is canonical; with `surface` (the printed span) it sets the digit
    grouping."""
    cfg = config()
    kind = SpanKind(kind)
    base = cfg["kinds"][kind.value]
    rate, before, group, after = base["max_rate"], base["before"], base["group"], base["after"]
    evidence, source = "assumed", cfg["source"]
    if norm := _norm(kind.value, language):
        rate, pause, source = norm
        before, group, after = (pause if x else 0 for x in (before, group, after))
        evidence = "measured"

    names = []
    if context.channel is not Channel.phone:
        names.append(context.channel.value)
    if context.slow_pace:
        names.append("slow_pace")
    if context.repeat_requests:
        names.append("repeat_1" if context.repeat_requests == 1 else "repeat_2")
    for name in names:
        factor = cfg["context"][name]
        rate *= factor["rate"]
        before, group, after = (x * factor["pause"] for x in (before, group, after))
    if names:
        evidence = "assumed"
        source += f"; adjusted for {', '.join(names)} (assumed)"

    return SpanTarget(
        kind=kind,
        language=language,
        rate_unit=base["rate_unit"],
        max_rate=round(rate, 3),
        pause_before_ms=round(before),
        group_pause_ms=round(group),
        pause_after_ms=round(after),
        grouping=digit_groups(kind, value, surface) if base.get("digit_groups") else [],
        emphasis=base.get("emphasis", False),
        evidence=evidence,
        source=source,
        pause_gates=cfg["norms"]["pause_gates"],
    )
