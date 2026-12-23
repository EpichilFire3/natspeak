"""Friction events: each time a plan wanted a control the vendor does not usably offer (design section 6).

`FrictionLog` collects the events of one attempt, at most one per need, shares a workaround's cost among
the needs it served (so totals by need add up to what was really spent), and appends them to
`<out_dir>/friction.jsonl` (an event already there is not written again).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from voice_ai.contracts import Language, SpanKind, Verdict

from .models import CapabilityRow, FrictionEvent, FrictionReason, Need

FILE_NAME = "friction.jsonl"

_AUDIBLE_RISK = {
    "stitched": "audible seam, and the voice or intonation may change between requests",
    "warp": "vocoder artefacts, worse if the word timings are wrong",
    "aligner": "wrong word times put a cut or a stretch in the wrong place",
    "punctuation": "the pause may be short or missing",
}


def reason_for(row: CapabilityRow, language: Language) -> FrictionReason | None:
    """Why the row cannot be used for this language; None if it can."""
    if row.usable_for(language):
        return None
    if row.native is None:
        return FrictionReason.missing
    if row.verdict is Verdict.ignored:
        return FrictionReason.ignored
    if row.verdict is Verdict.rejected:
        return FrictionReason.rejected
    return FrictionReason.untested  # untested, or measured on other languages only


def offered_by(row: CapabilityRow) -> str:
    if row.native is None:
        return "no control for this"
    measured = f", measured on {', '.join(row.languages)}" if row.languages else ""
    return f"{row.native!r} (verdict: {row.verdict}{measured})"


class FrictionLog:
    def __init__(
        self,
        caps: Any,
        *,
        provider: str,
        model: str,
        voice: str,
        language: Language,
        utterance_id: str,
        attempt_index: int,
    ):
        self.caps = caps
        self.language = language
        self.ids = {
            "provider": provider, "model": model, "voice": voice, "language": language,
            "utterance_id": utterance_id, "attempt_index": attempt_index,
        }  # fmt: skip
        self._entries: dict[Need, dict[str, Any]] = {}

    def row(self, need: Need) -> CapabilityRow:
        return self.caps.lookup(self.ids["provider"], self.ids["model"], self.ids["voice"], need)

    def want(
        self,
        need: Need,
        workaround: str,
        *,
        via: str = "",
        span_kind: SpanKind | None = None,
        reason: FrictionReason | None = None,
        offered: str | None = None,
    ) -> bool:
        """Note that the plan needed `need`. Records nothing if the row is usable and no `reason` is forced.

        `via` names the workaround's family ("stitched", "warp", "aligner", "punctuation"): costs passed to
        `charge` under that name are shared among its events. A second call for a need changes nothing,
        except that a forced reason replaces the row's.
        """
        row = self.row(need)
        why = reason or reason_for(row, self.language)
        if why is None:
            return False
        if need in self._entries:
            if reason:
                self._entries[need]["reason"] = reason
            return True
        self._entries[need] = {
            "need": need, "reason": why, "offered": offered or offered_by(row), "workaround": workaround,
            "via": via, "span_kind": span_kind, "audible_risk": _AUDIBLE_RISK.get(via, ""),
            "cost_inr": 0.0, "latency_ms": 0.0, "cpu_s": 0.0,
        }  # fmt: skip
        return True

    def charge(self, via: str, *, cost_inr: float = 0.0, latency_ms: float = 0.0, cpu_s: float = 0.0) -> None:
        """Split a workaround's extra cost equally among the events that used it."""
        users = [e for e in self._entries.values() if e["via"] == via]
        for e in users:
            e["cost_inr"] += max(cost_inr, 0.0) / len(users)
            e["latency_ms"] += max(latency_ms, 0.0) / len(users)
            e["cpu_s"] += max(cpu_s, 0.0) / len(users)

    def events(self) -> list[FrictionEvent]:
        return [
            FrictionEvent(**self.ids, **{k: v for k, v in e.items() if k != "via"})
            for e in self._entries.values()
        ]

    def write(self, out_dir: Path) -> list[FrictionEvent]:
        events = self.events()
        if events:
            append(events, out_dir)
        return events


def _identity(event: FrictionEvent) -> str:
    """Everything but the timings, which differ between two runs of the same attempt."""
    return event.model_dump_json(exclude={"latency_ms", "cpu_s"})


def append(events: list[FrictionEvent], out_dir: Path) -> Path:
    """Add the events the file does not already hold, so a rerun does not count them twice."""
    path = Path(out_dir) / FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    held = {_identity(e) for e in load(path)} if path.exists() else set()
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(e.model_dump_json() + "\n" for e in events if _identity(e) not in held))
    return path


def load(path: Path) -> list[FrictionEvent]:
    lines = Path(path).read_text("utf-8").splitlines()
    return [FrictionEvent.model_validate_json(line) for line in lines if line.strip()]
