"""The loop: realise a plan, check it, escalate only if a check failed. Design: docs/adapt-design.md, 5.

The result's `audio_path` is the chosen attempt, loudness-normalised once. The attempts in the trace keep the
vendor's level.

`max_cost_inr` covers synthesis and the loop's speech-to-text; a call that would pass it is not made (the
first synthesis always is). A recogniser says what a call will cost with `estimate_cost(duration_s)`; without
that, the dearest call so far is assumed. Latency cannot be known before a call, so `max_latency_s` is judged
by earlier ones and may be passed by one call. The measured `latency_ms` and `cpu_s` differ between runs, so
with a latency cap set even a warm rerun may stop elsewhere.

`when_no_rephrase="redraw"`: where the policy has no other plan for what failed (no other way to say a missed
value, or a failed gate with no higher level allowed), the last plan is drawn again, as a new vendor take
under the same budget. `redraws` names those attempts and why each was made. The default, "stop", ends there.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from voice_ai.adapt.checks import evaluate
from voice_ai.adapt.friction import append as append_friction
from voice_ai.adapt.models import (
    AdaptResult,
    Attempt,
    Budget,
    CheckTier,
    FrictionEvent,
    FrictionReason,
    Level,
    ListenerContext,
    Need,
    OnMiss,
    Plan,
    Recogniser,
    StopReason,
    Style,
    Trace,
)
from voice_ai.audio import read_wav, write_wav
from voice_ai.contracts import SpanKind, SynthStatus, Timing, Utterance
from voice_ai.cost.guard import estimate_inr
from voice_ai.quality.loudness import normalise_loudness

if TYPE_CHECKING:
    from voice_ai.cache.store import CacheStore
    from voice_ai.cost.guard import CostGuard

LOOP_SEED = 0  # the noise seed of the loop's channel; a scorer must use another
LENGTH_SLACK = 1.1  # a plan predicted this far over the length cap is not realised
REFUSED = "over budget"  # how the realiser's failed attempt words a spend cap's refusal
WhenNoRephrase = Literal["stop", "redraw"]


# The policy and the realiser are looked up when called, so tests can stand in for them.
def _make_plan(*args: Any, **kwargs: Any) -> Plan:
    from voice_ai.adapt.policy import make_plan

    return make_plan(*args, **kwargs)


def _next_plan(*args: Any, **kwargs: Any) -> Plan | None:
    from voice_ai.adapt.policy import next_plan

    return next_plan(*args, **kwargs)


def _readback_setting(on_miss: OnMiss | None) -> OnMiss:
    from voice_ai.adapt.policy import readback_setting

    return readback_setting(on_miss)


def _out_of_alternatives(attempts: list[Attempt], on_miss: OnMiss) -> bool:
    from voice_ai.adapt.policy import out_of_alternatives

    return out_of_alternatives(attempts, on_miss)


def _no_warp_events(
    attempts: list[Attempt], utterance: Utterance, vendor: dict[str, str]
) -> list[FrictionEvent]:
    """One event where the ladder reached the stitch rung and could not go on to warp."""
    from voice_ai.adapt.policy import can_warp

    at = next((a.index for a in attempts if a.plan.level >= Level.native), None)
    if at is None or can_warp(vendor["provider"]):
        return []
    return [FrictionEvent(
        **vendor, need=Need.word_timings, reason=FrictionReason.missing,
        offered="no word times in the answer",
        workaround="none: warp needs word times the vendor does not return, so the ladder stops at stitching",
        utterance_id=utterance.id, attempt_index=at, language=utterance.language,
    )]  # fmt: skip


def _realise(*args: Any, **kwargs: Any) -> tuple[Attempt, Timing | None, list[FrictionEvent]]:
    from voice_ai.adapt.realise import realise

    return realise(*args, **kwargs)


def adapt(
    utterance: Utterance,
    context: ListenerContext,
    *,
    provider: str,
    model: str,
    voice: str = "default",
    caps: Any,
    recogniser: Recogniser,
    budget: Budget | None = None,
    out_dir: Path | str,
    store: CacheStore | None = None,
    guard: CostGuard | None = None,
    only_plan: Plan | None = None,
    on_readback_miss: OnMiss | None = None,
    max_level: Level | None = None,
    when_no_rephrase: WhenNoRephrase = "stop",
    style: Style = "v3",
    style_options: dict[str, Any] | None = None,
) -> AdaptResult:
    """Say one utterance, doing as little as the checks allow.

    With `only_plan` (the redraw control) that plan alone is drawn again and again (`draw` 0, 1, 2, ...)
    under the same checks, stopping rules, budget and selector. The plain reading is still made once, outside
    the attempts, as the length reference. `on_readback_miss` overrides the config's setting (see
    `adapt.policy`); the one used is written in the trace. No plan above `max_level` is made: `Level.text`
    keeps every delivery lever off, whichever gate fails. `when_no_rephrase`: see the top of this file.
    `style`: the words and groups of level 1 and above (see `adapt.policy`). `style_options`: the options of
    style v3 (`text.style_v3.Options`), for that style only. Style v3 says a phone number or code twice, so
    the default length cap is doubled for a line that holds one; a cap the caller sets is kept.
    """
    if when_no_rephrase not in get_args(WhenNoRephrase):
        raise ValueError(f"when_no_rephrase is 'stop' or 'redraw', not {when_no_rephrase!r}")
    on_miss = _readback_setting(on_readback_miss)
    budget = budget or Budget()
    out = Path(out_dir) / _safe(utterance.id)
    vendor = {"provider": provider, "model": model, "voice": voice}
    if style == "v3" and (style_options or {}).get("repeat", True):
        context = _room_to_repeat(context, utterance)
    attempts: list[Attempt] = []
    timings: list[Timing | None] = []
    friction: list[FrictionEvent] = []
    baseline: float | None = None
    start_rung = _start_rung(context)
    unaffordable = False

    def realise(plan: Plan, index: int, folder: Path, previous=None, draw: int = 0):
        return _realise(plan, utterance, caps=caps, attempt_index=index, out_dir=folder, store=store,
                        guard=guard, previous=previous, draw=draw, **vendor)

    def check(i: int, *, final: bool = False) -> None:
        """Score attempt `i`; a recogniser is not asked about level 0 when the context starts higher."""
        nonlocal unaffordable
        a = attempts[i]
        if a.status is not SynthStatus.ok or a.audio_path is None:
            return
        ask = recogniser if final or only_plan is not None or i or not start_rung else None
        if ask is not None:
            price = _stt_estimate(recogniser, attempts, a.duration_s or 0.0)
            if price and sum(x.total_cost_inr for x in attempts) + price > budget.max_cost_inr + 1e-9:
                ask, unaffordable = None, True
        card = evaluate(a, utterance, context, timings[i], baseline, ask, LOOP_SEED, force=final)
        attempts[i] = Attempt.model_validate({**dict(a), "scorecard": card})

    if only_plan is not None and only_plan.level:
        plain = _make_plan(utterance, context, 0, caps, style=style, **vendor)
        reference, _, _ = realise(plain, 0, out / "reference")
        baseline = reference.duration_s if reference.status is SynthStatus.ok else None

    stop = StopReason.no_more_levers
    while True:
        plan = _plan_for(
            utterance, context, attempts, caps, vendor, only_plan, start_rung, baseline, on_miss,
            {"style": style} | ({"style_options": style_options} if style_options else {}),
        )
        if plan is not None and max_level is not None and plan.level > max_level:
            plan = None
        if plan is None and only_plan is None and when_no_rephrase == "redraw":
            last = attempts[-1]
            # Where the context starts higher, the plain reading is a reference, not a candidate to redraw.
            if (last.plan.level or not start_rung) and _redraw_reason(last):
                plan = last.plan
        if plan is None:
            if len(attempts) >= budget.max_attempts:  # both limits are spent; say the budget's
                stop = StopReason.max_attempts
            elif only_plan is None and _out_of_alternatives(attempts, on_miss):
                stop = StopReason.no_more_alternatives
            break
        if attempts:
            if only_plan is None and _too_long(plan, context, baseline):
                break
            over = _over_budget(plan, attempts, budget, provider, model, recogniser)
            if over:
                stop = over
                break
        index = len(attempts)
        previous = None
        if only_plan is None and (best := _best(attempts, context)) is not None:
            previous = (attempts[best], timings[best])
        # The first take of a plan is draw 0; a plan comes back only to be drawn again.
        draw = index if only_plan is not None else sum(plan == a.plan for a in attempts)
        attempt, timing, events = realise(plan, index, out, previous, draw)
        attempts.append(attempt.model_copy(update={"index": index, "draw": draw}))
        timings.append(timing)
        friction += events
        if attempt.status is not SynthStatus.ok and (attempt.error or "").startswith(REFUSED):
            stop = StopReason.max_cost  # the spend caps would refuse every later request too
            break
        if baseline is None and plan.level == 0 and attempt.status is SynthStatus.ok:
            baseline = attempt.duration_s
        check(index)
        card = attempts[index].scorecard
        # A start above the bottom rung means the plain reading is not good enough, whatever it scores.
        if card and card.passed and (index or not start_rung or only_plan is not None):
            stop = StopReason.passed
            break
        if unaffordable:
            stop = StopReason.max_cost
            break
        if card and (broken := _recogniser_error(attempts[index])):
            stop = StopReason.max_cost if broken == "recogniser_budget" else StopReason.no_more_levers
            break

    if only_plan is None and (events := _no_warp_events(attempts, utterance, vendor)):
        friction = [f for f in friction if f.need is not Need.word_timings] + events
        append_friction(events, out)

    if stop is StopReason.passed:
        chosen = len(attempts) - 1
    else:
        _score_the_rest(attempts, context, budget, recogniser, check)
        chosen = _best(attempts, context)
    return _result(utterance, context, vendor, attempts, chosen, stop, friction, out, on_miss)


def _room_to_repeat(context: ListenerContext, utterance: Utterance) -> ListenerContext:
    """The context with its default length caps doubled when a phone number or code will be said twice."""
    if not any(s.kind in (SpanKind.phone, SpanKind.code) for s in utterance.spans):
        return context
    caps = {"max_length_ratio", "max_length_ratio_repeat"} - context.model_fields_set
    return context.model_copy(update={name: 2 * getattr(context, name) for name in caps})


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name).lstrip(".") or "utterance"


def _plan_for(
    utterance, context, attempts, caps, vendor, only_plan, start_rung, baseline, on_miss, how
) -> Plan | None:
    if only_plan is not None:
        return only_plan
    if not attempts:
        return _make_plan(utterance, context, 0, caps, **vendor, **how)
    if len(attempts) == 1 and start_rung:
        plan = _make_plan(utterance, context, start_rung, caps, baseline_s=baseline, **vendor, **how)
        if not _too_long(plan, context, baseline):
            return plan
    plan = _next_plan(utterance, context, list(attempts), caps, on_readback_miss=on_miss, **vendor, **how)
    # The same plan again would only return the same cached audio.
    return None if plan is not None and any(plan == a.plan for a in attempts) else plan


def _redraw_reason(last: Attempt) -> str | None:
    """Why the plan of `last` is worth another take, or None: it was refused, or nothing in it failed."""
    if last.audio_path is None or last.scorecard is None:
        return None
    if any(c.gate and not c.passed and c.tier < CheckTier.recogniser for c in last.scorecard.checks):
        return "redraw_signal_gate"
    if any(s.correct is False for s in last.scorecard.spans):
        return "redraw_no_rephrase"
    return None


def redraws(trace: Trace) -> dict[int, str]:
    """{attempt index: reason} for each attempt `when_no_rephrase="redraw"` added to an adaptive trace."""
    return {a.index: _redraw_reason(trace.attempts[a.index - 1]) for a in trace.attempts if a.draw}


def _too_long(plan: Plan, context: ListenerContext, baseline: float | None) -> bool:
    predicted = plan.predicted_duration_s
    return bool(baseline and predicted and predicted / baseline > context.length_cap * LENGTH_SLACK)


def _stt_estimate(recogniser: Recogniser, attempts: list[Attempt], duration_s: float) -> float:
    """What transcribing a clip of this length should cost: by the recogniser, else the dearest so far."""
    estimate = getattr(recogniser, "estimate_cost", None)
    if estimate is not None:
        try:
            return float(estimate(duration_s))
        except (LookupError, ValueError):  # no price for this model
            pass
    return max((a.scorecard.stt_cost_inr for a in attempts if a.scorecard), default=0.0)


def _stt_seconds(attempts: list[Attempt]) -> float:
    """The slowest speech-to-text call so far, or 0 before the first."""
    return max((a.scorecard.stt_latency_ms for a in attempts if a.scorecard), default=0.0) / 1000


def _over_budget(
    plan: Plan, attempts: list[Attempt], budget: Budget, provider: str, model: str, recogniser: Recogniser
):
    """The limit that one more attempt would break, judged by the last one, or None."""
    if len(attempts) >= budget.max_attempts:
        return StopReason.max_attempts
    last = attempts[-1]
    try:
        listed = estimate_inr(provider, model, len(plan.text))
    except (LookupError, ValueError):  # no price for this provider
        listed = 0.0
    spent = sum(a.total_cost_inr for a in attempts)
    duration = max(plan.predicted_duration_s or 0.0, last.duration_s or 0.0)
    stt = _stt_estimate(recogniser, attempts, duration)
    if spent + max(listed, last.cost_inr) + stt > budget.max_cost_inr + 1e-9:
        return StopReason.max_cost
    if budget.max_latency_s is not None:
        took = [_seconds(a) for a in attempts]
        heard = last.scorecard is not None and last.scorecard.recogniser is not None
        if sum(took) + took[-1] + (0.0 if heard else _stt_seconds(attempts)) > budget.max_latency_s:
            return StopReason.max_latency
    return None


def _seconds(a: Attempt) -> float:
    stt = a.scorecard.stt_latency_ms if a.scorecard else 0.0
    return (a.latency_ms + stt) / 1000  # latency_ms already holds the time of the CPU work


def _recogniser_error(attempt: Attempt) -> str | None:
    checks = attempt.scorecard.checks if attempt.scorecard else []
    return next((c.name for c in checks if c.tier is CheckTier.recogniser and c.name != "span_match"), None)


def _unusable(attempt: Attempt) -> bool:
    """Silent or non-finite audio: its loudness could not even be measured."""
    checks = attempt.scorecard.checks if attempt.scorecard else []
    return any(c.name == "loudness" and not c.passed and c.value is None for c in checks)


def _playable(attempts: list[Attempt], context: ListenerContext) -> list[int]:
    """Attempts that may be chosen: with audio and within the length cap, unless none is within it."""
    with_audio = [
        i for i, a in enumerate(attempts)
        if a.status is SynthStatus.ok and a.audio_path and not _unusable(a)
    ]
    fits = [
        i for i in with_audio
        if attempts[i].scorecard is None or attempts[i].scorecard.length_ratio <= context.length_cap + 1e-9
    ]
    return fits or with_audio


def _start_rung(context: ListenerContext) -> int:
    return 2 if context.repeat_requests >= 2 else int(context.repeat_requests == 1 or context.slow_pace)


def _best(attempts: list[Attempt], context: ListenerContext) -> int | None:
    """Most spans matched, then fewest failed gates, then shortest, then earliest.

    After a start at level 1, the plain reading is chosen only if more spans were heard in it than in every
    rewritten attempt, and a tie goes to the earliest of those: the plain reading is nearly always the
    shortest, so it would win every tie, a miss no wording can mend included.
    """
    from_text = _start_rung(context) == 1

    def key(i: int):
        card = attempts[i].scorecard
        if card is None:
            plain = attempts[i].plan.level is Level.default
            return (0, plain, i) if from_text else (0, 0, attempts[i].duration_s or 0.0, i)
        matched = sum(s.correct is True for s in card.spans)
        if from_text:
            return (-matched, attempts[i].plan.level is Level.default, i)
        failed = sum(c.gate and not c.passed for c in card.checks)
        return (-matched, failed, card.duration_s, i)

    return min(_playable(attempts, context), key=key, default=None)


def _score_the_rest(
    attempts: list[Attempt], context: ListenerContext, budget: Budget, recogniser: Recogniser, check
) -> None:
    """Put the candidates no recogniser has heard through every tier, within the budget's cost and latency,
    while the recogniser still answers."""
    candidates = _playable(attempts, context)
    if len(candidates) < 2 or any(_recogniser_error(a) for a in attempts):
        return
    for i in candidates:
        card = attempts[i].scorecard
        if card is not None and card.recogniser is not None:
            continue
        stt = _stt_estimate(recogniser, attempts, attempts[i].duration_s or 0.0)
        if sum(a.total_cost_inr for a in attempts) + stt > budget.max_cost_inr + 1e-9:
            return
        if budget.max_latency_s is not None:
            took = sum(_seconds(a) for a in attempts)
            if took >= budget.max_latency_s or took + _stt_seconds(attempts) > budget.max_latency_s:
                return
        check(i, final=True)
        if _recogniser_error(attempts[i]):
            return


def _result(utterance, context, vendor, attempts, chosen, stop, friction, out: Path, on_miss) -> AdaptResult:
    trace = Trace(
        utterance_id=utterance.id, context=context, attempts=attempts, chosen=chosen,
        stop_reason=StopReason.failed if chosen is None else stop, friction=friction,
        on_readback_miss=on_miss, **vendor,
    )
    if chosen is None:
        return AdaptResult(audio_path=None, scorecard=None, trace=trace)
    audio, sr = read_wav(attempts[chosen].audio_path)
    final = out / "final.wav"
    write_wav(final, normalise_loudness(audio, sr), sr)
    return AdaptResult(audio_path=final, sample_rate=sr, scorecard=attempts[chosen].scorecard, trace=trace)
