"""Turn a `Plan` into audio (design sections 3 and 6).

Three ways, chosen by the plan's levers:

- **request**: the whole text in one request, with `plan.params` (on Chirp, `breaks` and a span-level pace
  become SSML).
- **stitched** (`Lever.stitch_span`): the span is its own request at `LeverUse.value` pace, joined to its
  neighbours with the target pause. `value=None` means an exact pause only.
- **warp** (any `warp_*` lever): the kit's warp on the earlier default-pace audio of the same text, else on a
  new request.

Lever values mean what `adapt.policy` says they mean. A `warp_rate` with no value measures the span and slows
it to the target's max_rate. Warp and stitch pause lengths come from each span's `target`.

A vendor refusal, a spend cap, a missing key or a cache miss gives a failed `Attempt`, never an exception.
A damaged cache or ledger does raise: money is at stake.
"""

from __future__ import annotations

import hashlib
import re
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np

from voice_ai.analysis.measures import _sounding, find_pauses
from voice_ai.analysis.spans import active_level_dbfs, measure_span
from voice_ai.audio import read_wav, sha256_file, write_wav
from voice_ai.cache.store import (
    OFFLINE_PROVIDERS,
    REQUEST_REFUSED_CODES,
    CacheMiss,
    CacheStore,
    cached_synth,
)
from voice_ai.contracts import (
    MarkupDoc,
    Provider,
    SynthRequest,
    SynthResult,
    SynthStatus,
    Tag,
    TagKind,
    Timing,
    Utterance,
)
from voice_ai.cost.guard import CostGuard, OverBudget
from voice_ai.providers._http import MissingKey
from voice_ai.providers.registry import get_provider
from voice_ai.warp.apply import WarpConfig, apply_markup

from .friction import FrictionLog
from .models import (
    VENDOR_TIMINGS,
    Attempt,
    FrictionEvent,
    FrictionReason,
    Lever,
    LeverUse,
    Need,
    Plan,
    ShapedSpan,
    span_rate,
)
from .policy import repeat_start as lead_in_offset
from .targets import config

AlignerFn = Callable[[Path, str, str], Timing]

WARP_FLOOR = 0.72  # the warp flags stretches outside 0.7 to 1.4x
MIN_JOIN_S = 0.040  # silence at a join that asks for no pause
# The least silence at a join where the text had punctuation that the trimmed request edges drew as a pause.
_LONG_STOP, _SHORT_STOP = (re.compile(r"[।॥.?!…]\s*$"), 0.40), (re.compile(r"[,;:—–]\s*$"), 0.20)
_MARKS = "।॥.?!…,;:—–"
FADE_S = 0.005
END_FADE_S = 0.010
CUT_END_DB = -40.0  # a last stretch above this, against the clip's active level, has not died away
EDGE_KEEP_S = 0.010  # kept beyond the last frame that carries sound, to fade over
MAX_LEVEL_STEP_DB = 1.0
_WARP = {Lever.warp_rate, Lever.warp_pause, Lever.warp_emphasis}
# 404 is an unknown model or voice, and 401, 402, 403 and 429 are the account: none is about a control.
_PARAM_REFUSED_CODES = REQUEST_REFUSED_CODES - {404}


class _Failed(Exception):
    def __init__(
        self, status: SynthStatus, detail: str, code: int | None = None, sent: dict[str, Any] | None = None
    ):
        super().__init__(detail)
        self.status, self.detail = status, detail
        self.code, self.sent = code, sent or {}  # the vendor's answer and the parameters it answered


@dataclass
class _Run:
    """What one attempt has used so far."""

    provider: Provider
    model: str
    voice: str
    language: str
    store: CacheStore
    guard: CostGuard | None
    aligner: AlignerFn | None
    friction: FrictionLog
    hashes: list[str] = field(default_factory=list)
    results: list[SynthResult] = field(default_factory=list)
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    cpu_s: float = 0.0

    def request(self, text: str, params: dict[str, Any]) -> SynthRequest:
        return SynthRequest(
            provider=self.provider.name, model=self.model, voice=self.voice, text=text,
            language=self.language, params=params,
        )  # fmt: skip

    def synth(self, text: str, params: dict[str, Any]) -> SynthResult:
        try:
            result = cached_synth(self.provider, self.request(text, params), self.store, self.guard)
        except OverBudget as e:
            raise _Failed(SynthStatus.error, f"over budget, not sent: {e}") from None
        except (CacheMiss, MissingKey) as e:
            raise _Failed(SynthStatus.error, f"not sent: {e}") from None
        self.hashes.append(result.request_hash)
        self.cost_inr += result.cost_estimate
        self.latency_ms += result.latency_ms
        if result.status is not SynthStatus.ok or result.audio_path is None:
            status = result.status if result.status is not SynthStatus.ok else SynthStatus.error
            code = f"{result.error_code}: " if result.error_code else ""
            detail = f"{code}{result.error_detail or 'no audio'}"
            raise _Failed(status, detail, result.error_code, params)
        self.results.append(result)
        return result

    def align(self, audio_path: Path, text: str) -> Timing | None:
        """Word times from the aligner: the injected one, else the default for this provider. None, with no
        cost and nothing loaded, for a vendor without times while `planning.forced_aligner` is off."""
        offline = self.provider.name in OFFLINE_PROVIDERS
        if self.aligner is None and not offline and not config()["planning"]["forced_aligner"]:
            return None
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            aligner = self.aligner or default_aligner(self.provider.name)
            timing = aligner(audio_path, text, self.language)
        except Exception as e:  # the audio is paid for: whatever the aligner does, keep the attempt
            warnings.warn(f"the aligner failed: {type(e).__name__}: {e}", stacklevel=2)
            timing = None
        wall, cpu = (time.perf_counter() - t0) * 1000, time.process_time() - c0
        self.latency_ms += wall
        self.cpu_s += cpu
        self.friction.want(Need.word_timings, "forced aligner on the finished audio", via="aligner")
        self.friction.charge("aligner", latency_ms=wall, cpu_s=cpu)
        return timing

    def vendor_timing(self, result: SynthResult, text: str) -> Timing | None:
        timing = result.provider_timing
        if timing is None or not timing.words:
            return None
        if not timing.syllables:  # character times give words only; syllables come from the audio
            from voice_ai.timing.aligners import ElevenLabsCharAligner

            timing = ElevenLabsCharAligner(timing).align(result.audio_path, text, self.language)
        return timing


@lru_cache(maxsize=2)
def _built_aligner(kind: str) -> AlignerFn:
    from voice_ai.timing.aligners import get_aligner

    return get_aligner(kind).align


def default_aligner(provider: str) -> AlignerFn:
    """The neural aligner for real vendors (built once per process), else the offline segmenter."""
    from voice_ai.timing.neural import extra_installed

    offline = provider in OFFLINE_PROVIDERS or not extra_installed()
    return _built_aligner("segmenter" if offline else "mms")


@lru_cache(maxsize=8)
def _provider(name: str, out_dir: Path) -> Provider:
    try:
        return get_provider(name, out_dir=out_dir)
    except TypeError:  # a provider that writes no files takes no out_dir
        return get_provider(name)


def realise(
    plan: Plan,
    utterance: Utterance,
    *,
    provider: str | Provider,
    model: str,
    voice: str = "default",
    caps: Any,
    attempt_index: int,
    out_dir: Path,
    store: CacheStore | None = None,
    guard: CostGuard | None = None,
    previous: tuple[Attempt, Timing | None] | None = None,
    draw: int = 0,
    aligner: AlignerFn | None = None,
) -> tuple[Attempt, Timing | None, list[FrictionEvent]]:
    """Make the audio for `plan`. The Timing describes that audio, with offsets into `plan.text`.

    `previous` is the earlier attempt a warp should work on; it is used when its text is the plan's and it is
    a default-pace reading (no request parameters, no slowed piece, not warped). Draw n > 0 is cached under
    `<store>/draw<n>`, on the same spend ledger. `aligner` is (audio_path, text, language) -> Timing, for
    vendors that return no times.
    """
    out_dir = Path(out_dir)
    if isinstance(provider, str):
        provider = _provider(provider, out_dir / "vendor")
    store = store or CacheStore()
    if draw:
        guard = guard or CostGuard.from_settings(store.root / "ledger.jsonl")
        store = CacheStore(store.root / f"draw{draw}", store.mode)
    log = FrictionLog(
        caps, provider=provider.name, model=model, voice=voice, language=utterance.language,
        utterance_id=utterance.id, attempt_index=attempt_index,
    )  # fmt: skip
    run = _Run(provider, model, voice, utterance.language, store, guard, aligner, log)
    warped = any(u.lever in _WARP for u in plan.levers)
    _note_needs(run, plan, utterance)

    joins: list[float] = []
    path: Path | None = None
    timing: Timing | None = None
    duration = repeat_start = None
    status, error = SynthStatus.ok, None
    try:
        if warped:
            audio, sr, timing, joins = _warp(run, plan, previous)
        elif any(u.lever is Lever.stitch_span or _is_span_pace(run, u) for u in plan.levers):
            audio, sr, timing, joins = _stitch(run, plan)
        else:
            result = run.synth(plan.text, _request_params(run, plan))
            audio, sr = read_wav(result.audio_path)
            audio = _end_cleanly(run, audio, sr)
            timing = run.vendor_timing(result, plan.text)

        name = _file_name(utterance.id, run, plan, draw, attempt_index)
        path = out_dir / "audio" / name
        write_wav(path, audio, sr)
        duration = len(audio) / sr
        if timing is None and plan.spans:
            timing = run.align(path, plan.text)
        if timing is not None:
            timing = timing.model_copy(update={"audio_sha256": sha256_file(path)})
        if plan.say_twice:
            repeat_start = _repeat_start(plan, timing, audio, sr)
        if not warped and timing is not None:
            _check_punctuation(run, plan, timing, audio, sr)
    except _Failed as e:
        status, error, path, timing = e.status, e.detail, None, None
        joins, duration = [], None
        if e.status is SynthStatus.rejected:
            _note_rejection(run, plan, e)

    attempt = Attempt(
        index=attempt_index, plan=plan, status=status, audio_path=path, duration_s=duration,
        request_hashes=run.hashes, cost_inr=run.cost_inr, latency_ms=run.latency_ms, cpu_s=run.cpu_s,
        error=error, joins_s=joins, repeat_start_s=repeat_start, draw=draw,
    )  # fmt: skip
    return attempt, timing, log.write(out_dir)


def _file_name(utterance_id: str, run: _Run, plan: Plan, draw: int, index: int) -> str:
    key = f"{utterance_id}|{run.provider.name}|{run.model}|{run.voice}|{draw}|{plan.model_dump_json()}"
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", utterance_id)[:60]
    return f"{safe}-a{index}-{hashlib.sha256(key.encode()).hexdigest()[:12]}.wav"


# --- What the plan needed ---------------------------------------------------------------------------


def _kind(utterance: Utterance, plan: Plan, span_index: int | None):
    if span_index is None:
        span_index = plan.spans[0].span_index if plan.spans else None
    return None if span_index is None else utterance.spans[span_index].kind


def _is_span_pace(run: _Run, use: LeverUse) -> bool:
    """A span-level pace that this adapter cannot send, so the span has to be stitched."""
    return (
        use.lever is Lever.pace_request
        and use.span_index is not None
        and run.provider.name != "google_chirp"
    )


def _note_needs(run: _Run, plan: Plan, utterance: Utterance) -> None:
    log = run.friction
    for use in plan.levers:
        kind = _kind(utterance, plan, use.span_index)
        if use.lever is Lever.warp_rate:
            need = Need.request_pace if use.span_index is None else Need.span_pace
            log.want(need, "kit warp stretches the audio", via="warp", span_kind=kind)
        elif use.lever is Lever.warp_pause:
            log.want(Need.exact_pause, "kit warp sets the silence", via="warp", span_kind=kind)
        elif use.lever is Lever.warp_emphasis:
            log.want(Need.span_emphasis, "kit warp raises pitch, length and level", via="warp",
                     span_kind=kind)  # fmt: skip
        elif use.lever is Lever.stitch_span:
            if use.value is not None:
                log.want(Need.span_pace, "span sent as its own request at a slower pace and stitched",
                         via="stitched", span_kind=kind)  # fmt: skip
            _note_stitched_pause(run, plan, use, kind)
            if not log.row(Need.continuity).usable_for(run.language) or run.provider.name != "elevenlabs":
                log.want(Need.continuity, "pieces sent with no context; a pause hides the change",
                         via="stitched", span_kind=kind)  # fmt: skip
        elif use.lever is Lever.pace_request:
            if use.span_index is None:
                log.want(Need.request_pace, "sent anyway; its effect is not established", span_kind=kind)
            elif _is_span_pace(run, use):
                log.want(Need.span_pace, "span sent as its own request and stitched", via="stitched",
                         span_kind=kind, reason=FrictionReason.missing,
                         offered="nothing this adapter can send")  # fmt: skip
                _note_stitched_pause(run, plan, use, kind)
            else:
                log.want(Need.span_pace, "sent anyway; its effect is not established", span_kind=kind)
        elif use.lever is Lever.pause_markup:
            if run.provider.name == "google_chirp":
                log.want(Need.exact_pause, "sent anyway; its effect is not established", span_kind=kind)
            else:
                log.want(Need.exact_pause, "punctuation in the text only", via="punctuation", span_kind=kind,
                         reason=None if not log.row(Need.exact_pause).usable_for(run.language)
                         else FrictionReason.missing)  # fmt: skip


def _note_stitched_pause(run: _Run, plan: Plan, use: LeverUse, kind) -> None:
    """A stitch puts the target silence at the span's edges, standing in for an exact-pause control."""
    spans = _spans_for(plan, use.span_index)
    edges = any(s.target.pause_before_ms or s.target.pause_after_ms for s in spans)
    groups = any(s.target.group_pause_ms and len(s.groups) > 1 for s in spans)
    if use.value is not None and not (edges or groups):
        return
    workaround = "span sent as its own request and stitched with silence"
    if groups:
        workaround += "; pauses between digit groups are left to punctuation, with no set length"
    run.friction.want(Need.exact_pause, workaround, via="stitched", span_kind=kind)


def _note_rejection(run: _Run, plan: Plan, refusal: _Failed) -> None:
    """Blame a control only if the refused request carried it and the refusal is about the request."""
    if refusal.code not in _PARAM_REFUSED_CODES:
        return
    sent, ssml = refusal.sent, str(refusal.sent.get("ssml", ""))
    for use in plan.levers:
        need = None
        if use.lever in (Lever.pace_request, Lever.stitch_span) and use.value is not None:
            name = use.param or run.friction.row(Need.request_pace).native or "pace"
            if use.lever is Lever.pace_request and use.span_index is not None and "<prosody" in ssml:
                need = Need.span_pace
            elif name in sent:  # a stitched piece is slowed through request pace
                need = Need.request_pace
        elif use.lever is Lever.pause_markup and ("breaks" in sent or "<break" in ssml):
            need = Need.exact_pause
        if need:
            run.friction.want(need, "none; the attempt failed", reason=FrictionReason.rejected)


def _check_punctuation(run: _Run, plan: Plan, timing: Timing, audio: np.ndarray, sr: int) -> None:
    """Punctuation between digit groups is meant to draw a pause. Report it when none is heard."""
    if not any(u.lever is Lever.punctuation for u in plan.levers):
        return
    silences = find_pauses(audio, sr, min_s=0.05)
    for span in plan.spans:
        for (_, left), (right, _) in zip(span.groups, span.groups[1:], strict=False):
            before = [w for w in timing.words if w.char_start < left]
            after = [w for w in timing.words if w.char_start >= right]
            if not before or not after:
                continue
            lo, hi = before[-1].end - 0.05, after[0].start + 0.05
            if not any(a < hi and b > lo for a, b in silences):
                run.friction.want(
                    Need.punctuation_pause, "none in this attempt; the warp can add exact pauses",
                    via="punctuation", reason=FrictionReason.ignored,
                    offered="punctuation in the text, which drew no pause here",
                    span_kind=span.target.kind,
                )  # fmt: skip
                return


# --- One request ------------------------------------------------------------------------------------


def _pause_points(plan: Plan, spans: list[ShapedSpan]) -> dict[int, float]:
    """char offset -> wanted silence in ms, before, inside and after each span."""
    points: dict[int, float] = {}
    for s in spans:
        t = s.target
        wanted = [(s.char_start, t.pause_before_ms), (s.char_end, t.pause_after_ms)]
        wanted += [(end, t.group_pause_ms) for _, end in s.groups[:-1]]
        for at, ms in wanted:
            spoken_before, spoken_after = plan.text[:at], plan.text[at:]
            if ms and re.search(r"\w", spoken_before) and re.search(r"\w", spoken_after):
                points[at] = max(ms, points.get(at, 0))
    return points


def _spans_for(plan: Plan, span_index: int | None) -> list[ShapedSpan]:
    return [s for s in plan.spans if span_index is None or s.span_index == span_index]


def _request_params(run: _Run, plan: Plan, start: int = 0, end: int | None = None) -> dict[str, Any]:
    """`plan.params` for the request that says plan.text[start:end]; on Chirp a span-level pace, with any
    breaks, is written as SSML.

    For a piece, breaks are moved to its offsets and only those between two of its words are kept: one at
    an edge belongs to the join.
    """
    params = dict(plan.params)
    end = len(plan.text) if end is None else end
    text = plan.text[start:end]
    if "breaks" in params and text != plan.text:
        breaks = [[at - start, ms] for at, ms in params.pop("breaks") if start < at < end]
        breaks = [
            [at, ms] for at, ms in breaks if re.search(r"\w", text[:at]) and re.search(r"\w", text[at:])
        ]
        if breaks:
            params["breaks"] = breaks
    rates = {
        u.span_index: float(u.value)
        for u in plan.levers
        if u.lever is Lever.pace_request and u.span_index is not None and u.value is not None
    }
    spans = [s for s in plan.spans if s.span_index in rates and start <= s.char_start and s.char_end <= end]
    if run.provider.name != "google_chirp" or not spans:
        return params
    marks = [(at, 1, f'<break time="{int(ms)}ms"/>') for at, ms in params.pop("breaks", [])]
    for s in spans:
        marks.append((s.char_start - start, 2, f'<prosody rate="{round(rates[s.span_index] * 100)}%">'))
        marks.append((s.char_end - start, 0, "</prosody>"))
    out, pos = [], 0
    for at, _, tag in sorted(marks):
        out += [escape(text[pos:at]), tag]
        pos = at
    params["ssml"] = f"<speak>{''.join(out)}{escape(text[pos:])}</speak>"
    return params


# --- Stitching --------------------------------------------------------------------------------------


@dataclass
class _Piece:
    char_start: int
    char_end: int
    use: LeverUse | None = None  # None: the text between spans
    span: ShapedSpan | None = None


def _pieces(plan: Plan, uses: dict[int, LeverUse]) -> list[_Piece]:
    """Cut the text around the stitched spans, only ever at white space.

    In style v2 a value that runs on into its next words ("साढ़े चार घंटे लगेंगे।") is not cut from them: its piece
    goes on to the next punctuation mark or the next stitched span.
    """
    text = plan.text
    cut: list[_Piece] = []
    for s in sorted(plan.spans, key=lambda s: s.char_start):
        if s.span_index not in uses:
            continue
        a, b = s.char_start, s.char_end
        while a > 0 and not text[a - 1].isspace():
            a -= 1
        while b < len(text) and not text[b].isspace():
            b += 1
        while (m := re.match(r"\s+[^\w\s]+(?=\s|$)", text[b:])) is not None:  # a spaced danda or dash
            b += m.end()
        if plan.style == "v2" and not s.target.pause_after_ms and text[b - 1] not in _MARKS:
            later = [x.char_start for x in plan.spans if x.span_index in uses and x.char_start >= b]
            end = min(later, default=len(text))
            mark = re.search(rf"[{_MARKS}]+(?=\s|$)", text[b:end])
            b = b + mark.end() if mark else end
        if cut and a < cut[-1].char_end:
            cut[-1].char_end = max(cut[-1].char_end, b)
        else:
            cut.append(_Piece(a, b, uses[s.span_index], s))
    pieces, pos = [], 0
    for p in cut:
        pieces += [_Piece(pos, p.char_start), p]
        pos = p.char_end
    pieces.append(_Piece(pos, len(text)))
    out = []
    for p in pieces:
        part = text[p.char_start : p.char_end]
        if not re.search(r"\w", part):
            continue
        p.char_start += len(part) - len(part.lstrip())
        p.char_end -= len(part) - len(part.rstrip())
        out.append(p)
    return out


def _piece_params(run: _Run, plan: Plan, piece: _Piece) -> dict[str, Any]:
    params = _request_params(run, plan, piece.char_start, piece.char_end)
    use = piece.use
    if use is None or use.value is None:
        return params
    row = run.friction.row(Need.request_pace)
    name = use.param or row.native
    if name is None:  # nothing to slow it with: stitching still gives the exact pause
        return params
    value = float(use.value)
    if row.lo is not None:
        value = max(value, row.lo)
    if row.hi is not None:
        value = min(value, row.hi)
    params[name] = value
    return params


def _sound_bounds(audio: np.ndarray, sr: int) -> tuple[int, int]:
    """First and last sample worth keeping: the stretch that carries sound, with a little to fade over."""
    mask, times = _sounding(audio.astype(np.float64), sr)
    if not mask.any():
        return 0, len(audio)
    at = times[mask]
    a = max(0, int((at[0] - EDGE_KEEP_S / 2) * sr))
    b = min(len(audio), int((at[-1] + EDGE_KEEP_S / 2) * sr) + 1)
    return a, b


def _end_cleanly(run: _Run, audio: np.ndarray, sr: int) -> np.ndarray:
    """The vendor's clip, faded out if it stops in the middle of a sound (and that is noted as friction)."""
    tail = audio[-max(1, int(END_FADE_S * sr)) :].astype(np.float64)
    level = active_level_dbfs(audio, sr)
    if not np.isfinite(level) or 10 * np.log10(np.mean(tail**2) + 1e-20) <= level + CUT_END_DB:
        return audio
    run.friction.want(
        Need.clean_ending, "10 ms fade-out: the vendor's clip ended mid-sound", reason=FrictionReason.missing,
        offered="the clip as it is, with no warning that it was cut",
    )  # fmt: skip
    return _fade(audio, sr, start=False, end=True, seconds=END_FADE_S)


def _fade(
    audio: np.ndarray, sr: int, start: bool, end: bool, seconds: float = FADE_S
) -> np.ndarray:
    n = min(int(seconds * sr), len(audio) // 2)
    out = audio.copy()
    if n:
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)).astype(np.float32)
        if start:
            out[:n] *= ramp
        if end:
            out[-n:] *= ramp[::-1]
    return out


def _join_silence(plan: Plan, left: _Piece, right: _Piece) -> float:
    """Seconds of silence between two pieces: the target pause, and no less than the punctuation drew."""
    wanted = [MIN_JOIN_S]
    if right.span is not None:
        wanted.append(right.span.target.pause_before_ms / 1000)
    if left.span is not None:
        wanted.append(left.span.target.pause_after_ms / 1000)
    for at, ms in plan.params.get("breaks", []):  # a break that falls between the two pieces
        after = plan.text[at : right.char_start]
        if left.char_start < at <= right.char_start and not re.search(r"\w", after):
            wanted.append(ms / 1000)
    ending = plan.text[left.char_start : left.char_end]
    wanted += [s for pattern, s in (_LONG_STOP, _SHORT_STOP) if pattern.search(ending)]
    return max(wanted)


def _say_pieces(
    run: _Run, plan: Plan, pieces: list[_Piece], context: bool
) -> tuple[list[np.ndarray], list[tuple[Timing | None, float]], int]:
    """One request per piece: (trimmed clips, (piece timing, seconds trimmed off its start), sample rate)."""
    clips: list[np.ndarray] = []
    timings: list[tuple[Timing | None, float]] = []
    sr = 0
    for i, p in enumerate(pieces):
        text = plan.text[p.char_start : p.char_end]
        params = _piece_params(run, plan, p)
        if context:
            if i:
                params["previous_text"] = plan.text[: p.char_start].strip()
            if i + 1 < len(pieces):
                params["next_text"] = plan.text[p.char_end :].strip()
        result = run.synth(text, params)
        audio, rate = read_wav(result.audio_path)
        if sr and rate != sr:
            raise _Failed(SynthStatus.error, f"stitched pieces have different sample rates: {sr} and {rate}")
        sr = rate
        audio = _end_cleanly(run, audio, sr)
        a, b = _sound_bounds(audio, sr)
        a = a if i else 0  # the outer edges of the utterance keep their padding
        b = b if i + 1 < len(pieces) else len(audio)
        clips.append(_fade(audio[a:b], sr, start=i > 0, end=i + 1 < len(pieces)))
        timings.append((run.vendor_timing(result, text), a / sr))
    return clips, timings, sr


def _stitch(run: _Run, plan: Plan) -> tuple[np.ndarray, int, Timing | None, list[float]]:
    uses = {
        u.span_index: u
        for u in plan.levers
        if u.span_index is not None and (u.lever is Lever.stitch_span or _is_span_pace(run, u))
    }
    pieces = _pieces(plan, uses) or [_Piece(0, len(plan.text))]
    context = run.provider.name == "elevenlabs" and run.friction.row(Need.continuity).usable_for(run.language)

    try:
        clips, timings, sr = _say_pieces(run, plan, pieces, context)
    except _Failed:  # what the earlier pieces cost bought nothing
        run.friction.charge("stitched", cost_inr=run.cost_inr, latency_ms=run.latency_ms)
        raise

    c0, t0 = time.process_time(), time.perf_counter()
    levels = [active_level_dbfs(c, sr) for c in clips]
    plain = [x for x, p in zip(levels, pieces, strict=True) if p.span is None and np.isfinite(x)]
    heard = plain or [x for x in levels if np.isfinite(x)]
    if heard:  # every piece within half a step of one reference, so no join steps by more than a whole one
        reference = float(np.mean(heard))
        for i, level in enumerate(levels):
            if np.isfinite(level) and abs(level - reference) > MAX_LEVEL_STEP_DB / 2:
                clips[i] = (clips[i] * 10 ** ((reference - level) / 20)).astype(np.float32)

    parts, joins, offsets, at = [], [], [], 0
    for i, clip in enumerate(clips):
        if i:
            # The kept edges are silence too, as far as the pause measure goes.
            gap = max(0.0, _join_silence(plan, pieces[i - 1], pieces[i]) - EDGE_KEEP_S)
            n = round(gap * sr)
            joins += [at / sr, (at + n) / sr]
            parts.append(np.zeros(n, dtype=np.float32))
            at += n
        offsets.append(at / sr)
        parts.append(clip)
        at += len(clip)
    audio = np.concatenate(parts)

    timing = None
    if all(t is not None for t, _ in timings):
        timing = _merge(timings, pieces, offsets, [len(c) / sr for c in clips])
    spent, wall = time.process_time() - c0, (time.perf_counter() - t0) * 1000
    run.cpu_s += spent
    run.latency_ms += wall

    whole = run.provider.estimate_cost(run.request(plan.text, dict(plan.params)))
    requests_ms = [r.latency_ms for r in run.results]
    run.friction.charge(
        "stitched", cost_inr=run.cost_inr - whole, cpu_s=spent,
        latency_ms=wall + sum(requests_ms) - max(requests_ms),  # one request would have been needed anyway
    )  # fmt: skip
    return audio, sr, timing, joins


def _merge(timings, pieces: list[_Piece], offsets: list[float], lengths: list[float]) -> Timing:
    words, syllables = [], []
    for (timing, trimmed), piece, offset, length in zip(timings, pieces, offsets, lengths, strict=True):

        def move(t: float, trimmed=trimmed, offset=offset, length=length) -> float:
            return offset + min(max(t - trimmed, 0.0), length)

        first = len(words)
        for w in timing.words:
            words.append(w.model_copy(update={
                "start": move(w.start), "end": move(w.end),
                "char_start": w.char_start + piece.char_start, "char_end": w.char_end + piece.char_start,
            }))  # fmt: skip
        for s in timing.syllables:
            syllables.append(s.model_copy(update={
                "start": move(s.start), "end": move(s.end), "word_index": s.word_index + first,
                "nucleus_start": move(s.nucleus_start), "nucleus_end": move(s.nucleus_end),
            }))  # fmt: skip
    return Timing(words=words, syllables=syllables, source=timings[0][0].source)


# --- Warp -------------------------------------------------------------------------------------------


def _warp(
    run: _Run, plan: Plan, previous: tuple[Attempt, Timing | None] | None
) -> tuple[np.ndarray, int, Timing, list[float]]:
    base_path = timing = None
    if previous is not None:
        attempt, earlier = previous
        if (
            attempt.audio_path is not None
            and attempt.plan.text == plan.text
            and not attempt.plan.params
            and not plan.params
            and not any(_changes_pace(u) for u in attempt.plan.levers)
        ):
            base_path, timing = attempt.audio_path, earlier
            run.hashes += attempt.request_hashes
    fresh = base_path is None
    if fresh:
        result = run.synth(plan.text, dict(plan.params))
        base_path = result.audio_path
        timing = run.vendor_timing(result, plan.text)
    audio, sr = read_wav(base_path)
    if fresh:  # an earlier attempt's audio has been seen to already
        audio = _end_cleanly(run, audio, sr)
    if timing is None:
        timing = run.align(base_path, plan.text)
    elif not timing.source.startswith(VENDOR_TIMINGS):
        run.friction.want(Need.word_timings, "forced aligner on the finished audio", via="aligner")
    if timing is None or not timing.words:
        run.friction.want(
            Need.word_timings, "none: the audio cannot be warped", reason=FrictionReason.missing,
            offered="no word times in the answer",
        )  # fmt: skip
        raise _Failed(SynthStatus.error, "the warp needs word times, and there are none")

    c0, t0 = time.process_time(), time.perf_counter()
    try:
        tags = _warp_tags(plan, timing, audio, sr)
        done = apply_markup(
            audio, sr, timing, MarkupDoc(plain_text=plan.text, tags=tags), WarpConfig(target_lufs=None)
        )
    except ValueError as e:
        raise _Failed(SynthStatus.error, f"warp failed: {e}") from None
    spent, wall = time.process_time() - c0, (time.perf_counter() - t0) * 1000
    run.cpu_s += spent
    run.latency_ms += wall
    run.friction.charge("warp", latency_ms=wall, cpu_s=spent)
    return done.audio, done.sr, done.timing, done.joins


def _changes_pace(use: LeverUse) -> bool:
    """A warp's rate is a factor on the default-pace reading, so audio already slowed cannot be its base."""
    return (
        use.lever in _WARP
        or use.lever is Lever.pace_request
        or (use.lever is Lever.stitch_span and use.value is not None)
    )


def _warp_tags(plan: Plan, timing: Timing, audio: np.ndarray, sr: int) -> list[Tag]:
    tags: list[Tag] = []
    pauses: dict[int, float] = {}
    for use in plan.levers:
        spans = _spans_for(plan, use.span_index)
        if use.lever is Lever.warp_rate:
            for s in spans:
                factor = use.value if use.value is not None else _rate_to_target(s, timing, audio, sr)
                factor = max(WARP_FLOOR, float(factor))
                if abs(factor - 1) > 0.01:
                    tags.append(Tag(kind=TagKind.rate, char_start=s.char_start, char_end=s.char_end,
                                    value=factor))  # fmt: skip
        elif use.lever is Lever.warp_emphasis:
            tags += [Tag(kind=TagKind.emphasis, char_start=s.char_start, char_end=s.char_end) for s in spans]
        elif use.lever is Lever.warp_pause:
            pauses.update(_pause_points(plan, spans))
    silences = find_pauses(audio, sr, min_s=0.02)
    for at, ms in sorted(pauses.items()):
        # The warp sets the silence at a point, so a longer one already there is asked to stay.
        before = [w for w in timing.words if w.char_end <= at]
        after = [w for w in timing.words if w.char_start >= at]
        if before and after:
            lo, hi = before[-1].end - 0.03, after[0].start + 0.03
            ms = max([ms, *((b - a) * 1000 for a, b in silences if a < hi and b > lo)])
        tags.append(Tag(kind=TagKind.pause, char_start=at, char_end=at, value=ms))
    return tags


def _rate_to_target(span: ShapedSpan, timing: Timing, audio: np.ndarray, sr: int) -> float:
    """The speed factor that brings the span down to its target rate; 1 if it is slow enough already."""
    if not span.units:
        return 1.0
    m = measure_span(audio, sr, timing, span.char_start, span.char_end)
    rate = span_rate(span.units, m.start_s, m.end_s, m.inner_pauses_s)
    return min(1.0, span.target.max_rate / rate)


# --- The repeated reading ---------------------------------------------------------------------------


def _repeat_start(plan: Plan, timing: Timing | None, audio: np.ndarray, sr: int) -> float:
    """Where the second reading, lead-in included, begins: the middle of the silence before it."""
    second = next(s for s in plan.spans if s.occurrence)
    head = plan.text[: second.char_start]
    at = lead_in_offset(plan)
    if at < 0:  # an unknown lead-in: the sentence that holds the repeated value
        ends = [m.end() for m in re.finditer(r"[।॥.?!…]\s+", head)]
        at = ends[-1] if ends else second.char_start
    duration = len(audio) / sr
    if timing is not None and timing.words:
        before = [w for w in timing.words if w.char_start < at]
        after = [w for w in timing.words if w.char_start >= at]
        if after:
            return min(duration, (before[-1].end + after[0].start) / 2 if before else after[0].start)
    guess = duration * at / len(plan.text)
    near = [(a + b) / 2 for a, b in find_pauses(audio, sr, min_s=0.1)]
    return min(near, key=lambda t: abs(t - guess), default=guess)
