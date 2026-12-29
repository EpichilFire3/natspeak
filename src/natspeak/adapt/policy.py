"""Turn an utterance and a listener context into a Plan, and pick the next one after a failed attempt.

What the levers in a Plan ask of the realiser (targets in `ShapedSpan.target` are never tightened here; the
lever values carry the request):

- `pace_request`, span_index None: the whole request at speed `value`; `plan.params[param]` holds it too.
- `pace_request` with a span_index: the vendor's own span-level rate control, speed `value`.
- `stitch_span`: synthesise the span on its own; `value` is the speed for its piece (request pace
  `param`), or None for an exact pause only.
- `pause_markup`: `plan.params["breaks"]` holds [char offset, ms] pairs.
- `warp_rate`: stretch the span to speed `value` of the default-pace reading (never below 0.72).
- `warp_pause`, `warp_emphasis`: pauses and emphasis as in the span's target.

Levers answer what failed. A failed signal gate (the span's rate, a pause) is answered by the delivery: a
rung up, pace, stitching or warp. A recogniser miss with the gates passed is answered by the words: the next
way of saying the missed value (`text.spoken.variants`, `ShapedSpan.form`), with nothing else changed. The
setting `on_readback_miss: slow` brings back the earlier reflex of slowing the missed span.

`style` picks the words and groups: "v1" is `text.spoken.variants` with groups cut by count, "v2" is
`text.style_v2` (written gaps, a break before the paise, half and quarter words), "v3" is `text.style_v3`,
natural speech, by the rules of docs/natural-speech.md. v3 is the default; the benchmark names v1,
whose texts its cached audio was made from. `style_options` are the fields of `style_v3.Options`.

Style v3 says every phone number and code again after the sentence that holds it, unless `repeat` is off. That
second reading is plain text of the plan: it has no `ShapedSpan`, so the levers above level 1 do not slow it.
It makes the audio longer, so a caller with a length cap should raise `ListenerContext.max_length_ratio`.

A speed below 1 is slower. A second reading (`say_twice`) is appended after the whole text, so everything
before `repeat_start(plan)` is the first reading.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from natspeak.contracts import CriticalSpan, SpanKind, SynthStatus, Utterance
from natspeak.text import ranges, spoken, style_v2, style_v3
from natspeak.text.schwa import syllable_count
from natspeak.text.tokens import tokenize_words

from .capabilities import Capabilities
from .models import (
    TEXT_LEVERS,
    VENDOR_TIMINGS,
    Attempt,
    CheckTier,
    Level,
    Lever,
    LeverUse,
    ListenerContext,
    Need,
    OnMiss,
    Plan,
    ShapedSpan,
    SpanTarget,
    Style,
    span_slowing_lever,
)
from .targets import config, target_for, units_in

_PUNCT = ",.;:!?।॥—–…(-"
# What an application may write beside a span that the spoken form already says.
_AMPM_AFTER = re.compile(r"\s*[AaPp]\.?\s?[Mm](?![A-Za-z])(?:\.(?=\s+[a-z]))?")
_RUPEE_BEFORE = re.compile(
    r"(?:₹|(?<![A-Za-z])(?:Rs\.?|INR)|(?<![\u0900-\u097f])रु\.|(?<![\u0a80-\u0aff])રૂ\.)\s*$"
)
# One word, and the sentence or clause is over.
_LAST_WORD = re.compile(r"\s+[^\s,;:।॥.?!]+\s*(?:[,;:।॥.?!](?=\s|$)|$)")
# What may stand between a part of the day and its time: "शाम को 5:30", "in the evening at 5:30".
_PART_LINKS = {
    "hi": ("को", "के", "की"), "mr": ("च्या",), "gu": ("ના", "ની", "એ"), "en": ("at",),
}  # fmt: skip


@dataclass
class _Half:
    """One number of a range such as "₹1-2 lakh", both of them marked. Its words depend on the other's."""

    first: bool
    forms: list[style_v2.Form]
    start: int  # what the words cover in the source text
    end: int
    runs_on: bool  # no pause after it


@dataclass
class _Said:
    """One span's spoken form; `groups` are offsets into `text`."""

    text: str
    groups: list[tuple[int, int]]
    units: int
    target: SpanTarget
    handled: bool = True
    form: int = 0
    half: _Half | None = None


def _split_at_commas(text: str) -> list[tuple[int, int]]:
    out, pos = [], 0
    for piece in text.split(","):
        core = piece.strip()
        if core:
            start = pos + piece.index(core)
            out.append((start, start + len(core)))
        pos += len(piece) + 1
    return out


def _word_char(c: str) -> bool:
    """A letter, digit or vowel sign: two of these side by side are read as one word."""
    return bool(c) and unicodedata.category(c)[0] in "LMN"


def _attached(rest: str, language: str, key: str) -> bool:
    """Whether the word written straight after a value is one of config[key] for the language."""
    words = tokenize_words(rest)
    return bool(words) and words[0][1] == 0 and words[0][0] in config()[key][language]


def _variants(kind: SpanKind, value: str, language: str, grouping: list[int]):
    return spoken.variants(kind, value, language, grouping or None)


def _options(style: Style, style_options: dict | None) -> style_v3.Options:
    if style_options and style != "v3":
        raise ValueError(f"style {style} takes no options")
    return style_v3.Options(**(style_options or {}))


def _around(utterance: Utterance, index: int) -> tuple[str, str]:
    """The text just before and just after a span, up to its neighbours."""
    span, spans = utterance.spans[index], utterance.spans
    floor = spans[index - 1].char_end if index else 0
    ceiling = spans[index + 1].char_start if index + 1 < len(spans) else None
    return utterance.text[floor : span.char_start], utterance.text[span.char_end : ceiling]


def _half(utterance: Utterance, index: int, style: Style, options: style_v3.Options) -> _Half | None:
    """The span as one number of a range (style v3), or None."""
    span, text, language = utterance.spans[index], utterance.text, utterance.language
    numbers = (SpanKind.amount, SpanKind.quantity)
    if style != "v3" or span.kind not in (*numbers, SpanKind.time, SpanKind.date):
        return None
    for r in ranges.find_ranges(text, language):
        if not r.start <= span.char_start < r.end:
            continue
        kinds = numbers if r.kind in numbers else (r.kind,)
        first = span.char_end <= r.low_end
        other = index + 1 if first else index - 1
        if not 0 <= other < len(utterance.spans):
            return None
        a, b = (span, utterance.spans[other]) if first else (utterance.spans[other], span)
        inside = r.start <= a.char_start and a.char_end <= r.low_end and r.high_start <= b.char_start
        if not inside or a.kind not in kinds or b.kind not in kinds or b.char_end > r.end:
            return None
        low, second, end = ranges.say(r, text, language, options, False, (a.value, b.value))
        if first:
            return _Half(True, [style_v2.Form(t, []) for t in low], r.start, r.low_end, True)
        x, y = r.figures
        runs_on = style_v3.ends_in_case(r.kind, r.high, language, text[x:y], r.sign, text[y:], options)
        return _Half(False, [second], r.high_start, end, runs_on)
    return None


def _say_half(span: CriticalSpan, half: _Half, language: str, context: ListenerContext, form: int) -> _Said:
    s = _say_forms(span, half.forms, language, target_for(span.kind, span.value, language, context), form)
    s.target = s.target.model_copy(update={"pause_after_ms" if half.first else "pause_before_ms": 0})
    s.half = half
    return s


def _count_forms(
    span: CriticalSpan, source: str, before: str, after: str, language: str, target: SpanTarget,
    style: Style, options: style_v3.Options,
) -> int:
    """How many ways there are to say a span."""
    if style == "v3":
        return len(style_v3.forms(span.kind, span.value, language, source, before, after, options))
    if style == "v2":
        return len(style_v2.forms(span.kind, span.value, language, source, after))
    return len(_variants(span.kind, span.value, language, target.grouping))


def _say_forms(
    span: CriticalSpan, forms: list[style_v2.Form], language: str, target: SpanTarget, form: int
) -> _Said:
    """`_say` for styles v2 and v3. Raises ValueError where the value cannot be said, as v1's tables do."""
    form = min(form, len(forms) - 1)
    said = forms[form]
    update: dict = {"grouping": said.sizes or []}
    if span.kind is SpanKind.amount and len(said.groups) > 1:  # the break between rupees and paise
        update["group_pause_ms"] = target.pause_before_ms
    if span.kind in (SpanKind.phone, SpanKind.code):
        units = sum(said.sizes) if said.sizes else units_in(span.value)
    else:
        units = sum(syllable_count(w, language) for w, _, _ in tokenize_words(said.text))
    if not units:
        raise ValueError("nothing to say")
    return _Said(said.text, said.groups, units, target.model_copy(update=update), form=form)


def _say(
    span: CriticalSpan, source: str, language: str, context: ListenerContext, style: Style, after: str = "",
    form: int = 0, before: str = "", options: style_v3.Options = style_v3.DEFAULT,
) -> _Said:
    """`before` and `after` are the text on either side; for v3 only up to the neighbouring spans."""
    target = target_for(span.kind, span.value, language, context, source)
    try:
        if style != "v1" and _attached(after, language, "ordinal_endings"):
            raise ValueError("an ordinal")
        if style == "v3":
            forms = style_v3.forms(span.kind, span.value, language, source, before, after, options)
            return _say_forms(span, forms, language, target, form)
        if style == "v2":
            forms = style_v2.forms(span.kind, span.value, language, source, after)
            return _say_forms(span, forms, language, target, form)
        # "2nd", "5वीं": the cardinal plus the ending is not a word, so the source is left as written.
        if _attached(after, language, "ordinal_endings"):
            raise ValueError("an ordinal")
        forms = _variants(span.kind, span.value, language, target.grouping)
        form = min(form, len(forms) - 1)
        text, grouping = forms[form]
        if span.kind in (SpanKind.phone, SpanKind.code):
            units = units_in(span.value)
            target = target.model_copy(update={"grouping": grouping or target.grouping})
        else:
            units = sum(syllable_count(w, language) for w, _, _ in tokenize_words(text))
        if not units:
            raise ValueError("nothing to say")
    except (ValueError, ArithmeticError, IndexError):
        target = target.model_copy(update={"grouping": []})
        return _Said(source, [], 0, target, handled=False)
    grouped = span.kind in (SpanKind.phone, SpanKind.code, SpanKind.date, SpanKind.address)
    return _Said(text, _split_at_commas(text) if grouped else [], units, target, form=form)


def _comma_fits_after(kind: SpanKind, rest: str, language: str, style: Style) -> bool:
    # A quantity's unit follows it, so they are not split.
    if kind is SpanKind.quantity or not rest[:1].isspace() or not rest.strip():
        return False
    if rest.lstrip()[0] in _PUNCT:
        return False
    if style == "v3" and kind is SpanKind.amount:
        if style_v3.CURRENCY_BENT.match(rest) or style_v3.SCALE_BENT.match(rest):
            return False  # "पाँच सौ रुपयों का": the text says the currency
    if style == "v3" and kind is SpanKind.time and style_v3.CLOCK_BENT.match(rest):
        return False
    words = tokenize_words(rest)
    if style != "v1" and kind in (SpanKind.phone, SpanKind.code):
        # Time to finish writing it down. With one small word left ("है।"), the mark after it gives it.
        small = words and words[0][0] in config()["no_comma_before"][language]
        return not (small and _LAST_WORD.match(rest))
    return not words or words[0][0] not in config()["no_comma_before"][language]


def _no_pause_after(kind: SpanKind, rest: str, language: str, style: Style) -> bool:
    """True when the value runs on into a word it belongs to (its unit, a particle): no pause is asked there,
    or it would split "45" from "दिनों"."""
    ahead = rest.lstrip()
    return bool(ahead) and ahead[0] not in _PUNCT and not _comma_fits_after(
        kind, " " + ahead, language, style
    )


def _repeated_words(
    utterance: Utterance, index: int, s: _Said, style: Style, options: style_v3.Options
) -> tuple[int, int]:
    """(start, end) of the source text around a span once words its spoken form already says are dropped.

    "शाम [5:30] बजे" is read as "शाम पाँच बजकर तीस मिनट": the outer शाम and बजे would be said twice.
    """
    span, language = utterance.spans[index], utterance.language
    start, end = span.char_start, span.char_end
    if s.half:
        return s.half.start, s.half.end
    if style == "v3" and s.handled:
        before, after = _around(utterance, index)
        source = utterance.text[start:end]
        ahead, behind = style_v3.beside(span.kind, span.value, language, source, before, after, options)
        return start - ahead, end + behind
    if not s.handled or span.kind not in (SpanKind.time, SpanKind.amount):
        return start, end
    lang = spoken.lang_code(language)
    lang_links = _PART_LINKS[lang]
    floor = utterance.spans[index - 1].char_end if index else 0
    ceiling = utterance.spans[index + 1].char_start if index + 1 < len(utterance.spans) else None
    before, after = utterance.text[floor:start], utterance.text[end:ceiling]
    if span.kind is SpanKind.amount:
        sign = _RUPEE_BEFORE.search(before)
        said = [w for w, _, _ in tokenize_words(s.text)]
        if sign and any(spoken.WORDS[code][k] in said for code in (lang, "en") for k in ("₹", "rupee")):
            start = floor + sign.start()
    if span.kind is SpanKind.time:
        if marker := _AMPM_AFTER.match(after):
            if re.search(r"(?: [AP]M| in the \w+| at night)$", s.text) or lang != "en":
                end += marker.end()
                after = after[marker.end() :]
        for part in spoken.DAY_PARTS[lang]:
            head = before.rstrip()
            for link in ("", *lang_links):
                stem = head.removesuffix(link).rstrip() if link and head.endswith(link) else head
                if (link and stem == head) or head == before:
                    continue
                if s.text.startswith(part + " ") and stem.endswith(part):
                    if not _word_char(stem[: -len(part)][-1:]):
                        start = floor + len(stem) - len(part)
            tail = after.lstrip()
            if (
                s.text.endswith(" " + part)
                and tail != after
                and tail.startswith(part)
                and not _word_char(tail[len(part) :][:1])
            ):
                end += len(after) - len(tail) + len(part)
                after = tail[len(part) :]
        units = config()["clock_words"][language]
    else:
        units = [spoken.WORDS[lang][k] for k in ("₹", "rupee")]
    tail = after.lstrip()
    words = tokenize_words(tail)
    if tail != after and words and words[0][1] == 0 and words[0][0] in units:
        said_words = [w for w, _, _ in tokenize_words(s.text)]
        if any(w in units for w in said_words) or (span.kind is SpanKind.time and "बजकर" in said_words):
            end += len(after) - len(tail) + words[0][2]
    return start, end


def _ends_in_case(
    utterance: Utterance, index: int, s: _Said, style: Style, options: style_v3.Options
) -> bool:
    """Whether the value took over a case ending written after it (₹500चे is "पाचशे रुपयांचे"). It runs on into
    the next word, as it does where the ending stays in the text, so no pause belongs there."""
    if style != "v3" or not s.handled:
        return False
    if s.half:
        return s.half.runs_on
    span = utterance.spans[index]
    source = utterance.text[span.char_start : span.char_end]
    before, after = _around(utterance, index)
    return style_v3.ends_in_case(span.kind, span.value, utterance.language, source, before, after, options)


def _repeats(utterance: Utterance, said: list[_Said], skip: int | None) -> dict[int, list[str]]:
    """Style v3: the phones and codes to say again, by the offset in the source text where that goes."""
    taken = [(s.char_start, s.char_end) for s in utterance.spans]
    out: dict[int, list[str]] = {}
    for i, (span, s) in enumerate(zip(utterance.spans, said, strict=True)):
        if s.handled and i != skip and span.kind in (SpanKind.phone, SpanKind.code):
            out.setdefault(style_v3.sentence_end(utterance.text, span.char_end, taken), []).append(s.text)
    return out


def _shape(
    utterance: Utterance, said: list[_Said], style: Style, options: style_v3.Options,
    repeats: dict[int, list[str]] | None = None,
) -> tuple[str, list[ShapedSpan], set[int]]:
    """(text, spans, indexes of spans given a comma) for level 1 and above."""
    text, prev, spans, punctuated = "", 0, [], set()
    repeats = repeats or {}

    def copied(so_far: str, a: int, b: int) -> str:
        """utterance.text[a:b], with what is said again put after its sentence."""
        out = ""
        for at in sorted(x for x in repeats if a <= x <= b):
            out += utterance.text[a:at]
            for value in repeats.pop(at):
                out += style_v3.again(value, utterance.language, so_far + out)
            a = at
        return out + utterance.text[a:b]

    for i, (span, s) in enumerate(zip(utterance.spans, said, strict=True)):
        start_at, end_at = _repeated_words(utterance, i, s, style, options)
        lead = copied(text, prev, start_at)
        changed = s.text != utterance.text[span.char_start : span.char_end]
        # "3/4" marked as two quantities is said "three by four".
        if fraction := style == "v3" and i and lead.strip() == "/" and s.handled and said[i - 1].handled:
            lead = f" {style_v3.BY[spoken.lang_code(utterance.language)]} "
        if s.half and not s.half.first:  # "one to two lakh"
            lead = f" {ranges.TO[spoken.lang_code(utterance.language)]} "
        if s.handled and s.target.pause_before_ms and lead[-1:].isspace() and not fraction:
            so_far = (text + lead).rstrip()
            if so_far and so_far[-1] not in _PUNCT:
                text, lead = so_far, ", "
                punctuated.add(i)
        text += lead
        # "Rs500", or two values written together: keep the new words apart from what comes before.
        if changed and _word_char(text[-1:]) and _word_char(s.text[:1]):
            text += " "
        start = len(text)
        text += s.text
        spans.append(_shaped(i, start, s))
        rest = utterance.text[end_at:]
        fits = _comma_fits_after(span.kind, rest, utterance.language, style)
        fits = fits and not _ends_in_case(utterance, i, s, style, options)
        if s.handled and s.target.pause_after_ms and fits:
            text += ","
            punctuated.add(i)
        # "15kg": a unit needs a space; a case suffix such as "ના" stays joined.
        elif changed and _word_char(rest[:1]) and _word_char(s.text[-1:]):
            if not _attached(rest, utterance.language, "joined_suffixes"):
                text += " "
        prev = end_at
    return text + copied(text, prev, len(utterance.text)), spans, punctuated


def _shaped(index: int, start: int, s: _Said, occurrence: int = 0) -> ShapedSpan:
    return ShapedSpan(
        span_index=index,
        occurrence=occurrence,
        char_start=start,
        char_end=start + len(s.text),
        groups=[(start + a, start + b) for a, b in s.groups],
        units=s.units,
        target=s.target,
        handled=s.handled,
        form=s.form,
    )


def repeat_start(plan: Plan) -> int | None:
    """Offset in plan.text where the lead-in of the second reading begins."""
    again = next((s for s in plan.spans if s.occurrence), None)
    if again is None:
        return None
    lead = config()["lead_in"][again.target.language]
    return plan.text.rfind(lead, 0, again.char_start)


def _clamp(x: float, lo: float, hi: float) -> float:
    return round(min(max(x, lo), hi), 2)


def _build(
    utterance: Utterance,
    context: ListenerContext,
    level: Level,
    caps: Capabilities,
    provider: str,
    model: str,
    voice: str,
    say_twice: int | None,
    baseline_s: float | None,
    speeds: dict[int, float],
    pauses: set[int],
    forms: dict[int, int] | None,
    style: Style,
    style_options: dict | None,
) -> Plan:
    """`speeds`: wanted speed (<= 1) per span for levels 2 and 3. `pauses`: spans whose pauses matter.
    `forms`: which spoken form each span takes at level 1 and above."""
    language = utterance.language
    forms = forms or {}
    options = _options(style, style_options)
    said = []
    for i, s in enumerate(utterance.spans):
        before, after = _around(utterance, i) if style == "v3" else ("", utterance.text[s.char_end :])
        source = utterance.text[s.char_start : s.char_end]
        if half := _half(utterance, i, style, options):
            said.append(_say_half(s, half, language, context, forms.get(i, 0)))
            continue
        said.append(_say(s, source, language, context, style, after, forms.get(i, 0), before, options))
    for i, (c, s) in enumerate(zip(utterance.spans, said, strict=True)):
        end = c.char_end if level is Level.default else _repeated_words(utterance, i, s, style, options)[1]
        ending = level is not Level.default and _ends_in_case(utterance, i, s, style, options)
        if ending or _no_pause_after(c.kind, utterance.text[end:], language, style):
            s.target = s.target.model_copy(update={"pause_after_ms": 0})

    if level is Level.default:
        spans = [
            _shaped(
                i,
                c.char_start,
                _Said(utterance.text[c.char_start : c.char_end], [], s.units, s.target, s.handled),
            )
            for i, (c, s) in enumerate(zip(utterance.spans, said, strict=True))
        ]
        return Plan(
            level=level, text=utterance.text, spans=spans, predicted_duration_s=baseline_s, style=style
        )

    repeats = _repeats(utterance, said, say_twice) if style == "v3" and options.repeat else {}
    text, spans, punctuated = _shape(utterance, said, style, options, repeats)
    levers: list[LeverUse] = []
    for i, s in enumerate(said):
        if not s.handled:
            continue
        levers.append(LeverUse(lever=Lever.spoken_forms, span_index=i))
        if s.form:
            levers.append(LeverUse(lever=Lever.rephrase, span_index=i, value=float(s.form)))
        if len(s.groups) > 1:
            levers.append(LeverUse(lever=Lever.grouping, span_index=i))
        if i in punctuated or len(s.groups) > 1:
            levers.append(LeverUse(lever=Lever.punctuation, span_index=i))

    if say_twice is not None:
        if not (0 <= say_twice < len(said) and said[say_twice].handled):
            raise ValueError(f"span {say_twice} cannot be repeated")
        end = "।" if language == "hi-IN" else "."
        text = text.rstrip()
        if text[-1] not in ".!?।॥":
            text += end
        text += f" {config()['lead_in'][language]}, "
        spans.append(_shaped(say_twice, len(text), said[say_twice], occurrence=1))
        text += said[say_twice].text + end
        levers.append(LeverUse(lever=Lever.say_twice, span_index=say_twice))

    handled = [i for i, s in enumerate(said) if s.handled]
    speeds = {i: v for i, v in speeds.items() if i in handled and v < 0.98}
    pauses = {
        i
        for i in pauses
        if i in handled
        and (said[i].target.pause_before_ms or said[i].target.pause_after_ms or len(said[i].groups) > 1)
    }
    params: dict = {}
    request_speed, span_speeds = 1.0, {}
    if level is Level.native:
        cfg = config()["planning"]

        def row(need: Need):
            return caps.lookup(provider, model, voice, need)

        pace, span_pace, exact = row(Need.request_pace), row(Need.span_pace), row(Need.exact_pause)
        # A speed is a number: a control that takes free text (a spoken-style prompt) cannot carry it.
        pace, span_pace = (
            r.model_copy(update={"languages": []}) if r.native in cfg["free_text_params"] else r
            for r in (pace, span_pace)
        )

        def speed(value: float, r) -> float:
            return _clamp(value, max(r.lo or 0.0, cfg["native_rate_floor"]), min(r.hi or 1.0, 1.0))

        critical = sum(utterance.spans[i].char_end - utterance.spans[i].char_start for i in handled)
        whole = (
            bool(speeds)
            and pace.usable_for(language)
            and not span_pace.usable_for(language)
            and (
                context.repeat_requests > 0
                or context.slow_pace
                or critical / len(utterance.text) >= cfg["most_critical_share"]
            )
        )
        if whole:
            request_speed = speed(min(speeds.values()), pace)
            params[pace.native] = request_speed
            levers.append(LeverUse(lever=Lever.pace_request, param=pace.native, value=request_speed))
        if exact.usable_for(language) and pauses:
            breaks = []
            for s in spans:
                if s.span_index not in pauses or s.occurrence:
                    continue
                t = s.target
                if t.pause_before_ms and s.char_start:
                    breaks.append([s.char_start, t.pause_before_ms])
                breaks += [[a, t.group_pause_ms] for a, _ in s.groups[1:] if t.group_pause_ms]
                if t.pause_after_ms and s.char_end < len(text):
                    breaks.append([s.char_end, t.pause_after_ms])
                levers.append(
                    LeverUse(
                        lever=Lever.pause_markup, span_index=s.span_index, param="breaks",
                        value=float(t.pause_before_ms),
                    )  # fmt: skip
                )
            if breaks:
                params["breaks"] = breaks
        for i in handled:
            slow = i in speeds and not whole
            how = span_slowing_lever(pace, span_pace, language)
            if slow and how is Lever.pace_request:
                span_speeds[i] = speed(speeds[i], span_pace)
                levers.append(
                    LeverUse(lever=how, span_index=i, param=span_pace.native, value=span_speeds[i])
                )
            elif slow and how is Lever.stitch_span:
                span_speeds[i] = speed(speeds[i], pace)
                levers.append(LeverUse(lever=how, span_index=i, param=pace.native, value=span_speeds[i]))
            elif i in pauses and not whole and not exact.usable_for(language):
                levers.append(LeverUse(lever=Lever.stitch_span, span_index=i))
    elif level is Level.warp:
        floor = config()["planning"]["warp_rate_floor"]
        for i in handled:
            if i in speeds:
                span_speeds[i] = _clamp(speeds[i], floor, 1.0)
                levers.append(LeverUse(lever=Lever.warp_rate, span_index=i, value=span_speeds[i]))
            if i in pauses:
                levers.append(LeverUse(lever=Lever.warp_pause, span_index=i))
            if said[i].target.emphasis and (i in speeds or i in pauses):
                levers.append(LeverUse(lever=Lever.warp_emphasis, span_index=i))

    predicted = None
    if baseline_s:
        # Time per character of the spoken-form reading, then what the levers add.
        reference = len(utterance.text) + sum(
            len(s.text.replace(",", "")) - (c.char_end - c.char_start)
            for c, s in zip(utterance.spans, said, strict=True)
        )
        per_char = baseline_s / max(reference, 1)
        added = len(text) - len(utterance.text) - reference + len(utterance.text)
        commas = text.count(",") - utterance.text.count(",")
        total = per_char * (reference + added - commas)
        total /= request_speed
        for s in spans:
            i = s.span_index
            if i in span_speeds:
                total += per_char * (s.char_end - s.char_start) * (1 / span_speeds[i] - 1)
            t = s.target
            if s.handled and (i in punctuated or len(s.groups) > 1 or i in pauses):
                total += (
                    t.pause_before_ms + t.pause_after_ms + t.group_pause_ms * max(len(s.groups) - 1, 0)
                ) / 1000
        predicted = round(total, 3)

    return Plan(
        level=level,
        text=text,
        spans=spans,
        params=params,
        levers=levers,
        say_twice=say_twice is not None,
        predicted_duration_s=predicted,
        style=style,
    )


def _wanted_speed(target: SpanTarget, measured_rate: float | None = None, misses: int = 0) -> float:
    cfg = config()["planning"]
    default = measured_rate or cfg["default_rate"][target.rate_unit]
    return min(1.0, target.max_rate / default) * cfg["tighten"] ** misses


def make_plan(
    utterance: Utterance,
    context: ListenerContext,
    level: Level | int,
    caps: Capabilities,
    provider: str,
    model: str,
    voice: str = "default",
    say_twice: int | None = None,
    baseline_s: float | None = None,
    forms: dict[int, int] | None = None,
    style: Style = "v3",
    rates: dict[int, float] | None = None,
    style_options: dict | None = None,
) -> Plan:
    """One open-loop plan: the context's targets applied to every span once.

    `say_twice` is the index of the span to repeat (level 1 and above). `baseline_s` is the level-0 duration,
    used to predict this plan's length. `forms` picks a spoken form per span (level 1 and above).
    `style` and `style_options`: see the top of this file. `rates` is the rate of each span measured on the
    plain reading; without it the config's usual rate is assumed, and a vendor that reads faster is slowed too
    little.
    """
    level = Level(level)
    if level is Level.default and say_twice is not None:
        raise ValueError("level 0 has no repeat")
    speeds = {
        i: _wanted_speed(target_for(s.kind, s.value, utterance.language, context), (rates or {}).get(i))
        for i, s in enumerate(utterance.spans)
    }
    return _build(
        utterance, context, level, caps, provider, model, voice, say_twice, baseline_s, speeds,
        set(range(len(utterance.spans))), forms, style, style_options,
    )  # fmt: skip


def _missed(attempt: Attempt) -> set[int]:
    card = attempt.scorecard
    return {s.span_index for s in card.spans if s.correct is False} if card else set()


def _same(a: Plan, b: Plan) -> bool:
    """Whether two plans would make the same audio, whatever their level numbers say."""

    def realised(p: Plan):
        return p.text, p.params, [u for u in p.levers if u.lever not in TEXT_LEVERS]

    return realised(a) == realised(b)


def _failed_gates(attempt: Attempt) -> list:
    """The gates the audio itself failed: what delivery answers. The recogniser's are not among them."""
    checks = attempt.scorecard.checks if attempt.scorecard else []
    return [c for c in checks if c.gate and not c.passed and c.tier < CheckTier.recogniser]


_PAUSE_CHECKS = ("pause_before", "pause_after", "group_pause")


def _diagnose(
    utterance: Utterance, context: ListenerContext, history: list[Attempt], on_miss: OnMiss
) -> tuple[dict[int, float], set[int]]:
    """Speeds and pause spans the next plan should work on, from what the attempts so far showed."""
    n = len(utterance.spans)
    targets = [target_for(s.kind, s.value, utterance.language, context) for s in utterance.spans]
    default_rate: dict[int, float] = {}  # measured on readings at the vendor's own pace
    for a in history:
        if a.scorecard and a.plan.level <= Level.text:
            default_rate |= {s.span_index: s.rate for s in a.scorecard.spans if s.rate}

    if on_miss == "rephrase":  # only failed gates point at a span
        failed = _failed_gates(history[-1])
        fast = {c.span_index for c in failed if c.name == "rate" and c.span_index is not None}
        short = {c.span_index for c in failed if c.name in _PAUSE_CHECKS and c.span_index is not None}
        rate_spans, pause_spans = fast, short
        times = [sum(any(c.name == "rate" and c.span_index == i for c in _failed_gates(a)) for a in history)
                 for i in range(n)]  # fmt: skip
        tightenings = [max(t - 1, 0) for t in times]
    else:
        misses = [sum(i in _missed(a) for a in history) for i in range(n)]
        last = next((a.scorecard for a in reversed(history) if a.scorecard), None)
        fast, short = set(), set()
        for score in last.spans if last else []:
            if score.span_index >= n:
                continue
            t = targets[score.span_index]
            if score.rate is not None and score.rate > t.max_rate:
                fast.add(score.span_index)
            for got, want in (
                (score.pause_before_ms, t.pause_before_ms),
                (score.pause_after_ms, t.pause_after_ms),
                (score.min_group_pause_ms, t.group_pause_ms),
            ):
                if got is not None and got < want:
                    short.add(score.span_index)
        missed = {i for i in range(n) if misses[i]}
        rate_spans, pause_spans = missed | fast, missed | short
        tightenings = misses
    if not rate_spans and not pause_spans:  # nothing points at a span: work on all of them
        rate_spans = pause_spans = set(range(n))
    speeds = {i: _wanted_speed(targets[i], default_rate.get(i), tightenings[i]) for i in rate_spans}
    return speeds, pause_spans


def _levers_of(plan: Plan) -> tuple[dict[int, float], set[int], int | None]:
    """The speeds, pause spans and repeated span that `_build` made this plan from."""
    used = [u for u in plan.levers if u.lever not in TEXT_LEVERS]
    speeds = {u.span_index: float(u.value) for u in used
              if u.span_index is not None and u.value is not None
              and u.lever in (Lever.pace_request, Lever.stitch_span, Lever.warp_rate)}  # fmt: skip
    for u in used:
        if u.lever is Lever.pace_request and u.span_index is None:
            speeds = {s.span_index: float(u.value) for s in plan.spans if s.handled}
    pauses = {u.span_index for u in used
              if u.lever in (Lever.stitch_span, Lever.pause_markup, Lever.warp_pause)}  # fmt: skip
    twice = next((s.span_index for s in plan.spans if s.occurrence), None)
    return speeds, pauses, twice


def _unrecognised(history: list[Attempt]) -> set[int]:
    """Spans of the last attempt that call for other words: a miss on shaped text whose audio passed."""
    if not history or history[-1].plan.level is Level.default or _failed_gates(history[-1]):
        return set()
    return _missed(history[-1])


def out_of_alternatives(history: list[Attempt], on_miss: OnMiss | None = None) -> bool:
    """Why `next_plan` had nothing more, when the last thing wanted was another way to say a value."""
    return readback_setting(on_miss) == "rephrase" and bool(_unrecognised(history))


def readback_setting(on_miss: OnMiss | None = None) -> OnMiss:
    """`on_miss`, or config/adapt_targets.yaml's planning.on_readback_miss."""
    value = on_miss or config()["planning"]["on_readback_miss"]
    if value not in ("rephrase", "slow"):
        raise ValueError(f"on_readback_miss is 'rephrase' or 'slow', not {value!r}")
    return value


def _repeat_index(utterance: Utterance, history: list[Attempt], handled: set[int]) -> int | None:
    order = config()["repeat_priority"]
    missed: set[int] = next((_missed(a) for a in reversed(history) if a.scorecard), set())
    choices = (missed & handled) or handled
    return min(choices, key=lambda i: (order.index(utterance.spans[i].kind.value), i), default=None)


def _best(history: list[Attempt]) -> Attempt:
    """Most spans matched, then fewest failed gates, then shortest; attempts without audio last."""

    def key(a: Attempt):
        card = a.scorecard
        return (
            a.audio_path is None,
            -sum(s.correct is True for s in card.spans) if card else 0,
            sum(c.gate and not c.passed for c in card.checks) if card else 0,
            a.duration_s or 0.0,
        )

    return min(history, key=key)


def can_warp(provider: str) -> bool:
    """Warp needs word times: the vendor's, or a forced aligner's where the setting allows one."""
    return provider in VENDOR_TIMINGS or bool(config()["planning"]["forced_aligner"])


def next_plan(
    utterance: Utterance,
    context: ListenerContext,
    history: list[Attempt],
    caps: Capabilities,
    provider: str,
    model: str,
    voice: str = "default",
    on_readback_miss: OnMiss | None = None,
    style: Style = "v3",
    style_options: dict | None = None,
) -> Plan | None:
    """The next thing to try, or None when nothing new is left.

    A recogniser miss on shaped text whose gates passed gives the same plan with the next spoken form of each
    missed span, or None once they are all used. Anything else climbs the ladder: level 0, 1, 2, 3 (and, with
    `on_readback_miss="slow"` or two repeat requests, one span said twice). A plan already tried is never
    returned, a plan predicted to break the length cap is replaced or skipped, and there are at most five.
    """
    cfg = config()["planning"]
    on_miss = readback_setting(on_readback_miss)
    if len(history) >= cfg["max_plans"]:
        return None
    asked_again = context.repeat_requests > 0 or context.slow_pace
    baseline = history[0].duration_s if history and history[0].plan.level is Level.default else None
    forms = {s.span_index: s.form for s in history[-1].plan.spans} if history else {}

    def build(
        level: Level, twice: int | None, speeds: dict[int, float], pauses: set[int], said=forms
    ) -> Plan:
        return _build(
            utterance, context, level, caps, provider, model, voice, twice, baseline, speeds, pauses, said,
            style, style_options,
        )

    if not history:
        return build(Level.default, None, {}, set())
    last = history[-1]
    if last.scorecard and last.scorecard.passed and not (asked_again and len(history) == 1):
        return None
    cap = baseline * context.length_cap * cfg["cap_slack"] if baseline else None

    def fits(plan: Plan) -> bool:
        too_long = cap and plan.predicted_duration_s and plan.predicted_duration_s > cap
        return not too_long and not any(_same(plan, a.plan) for a in history)

    missed_now = _unrecognised(history) if on_miss == "rephrase" else set()
    if missed_now:
        speeds, pauses, twice = _levers_of(last.plan)
        said = dict(forms)
        count = {}
        for i, s in enumerate(utterance.spans):
            if i in missed_now and any(p.span_index == i and p.handled for p in last.plan.spans):
                source, after = utterance.text[s.char_start : s.char_end], utterance.text[s.char_end :]
                before, after = _around(utterance, i) if style == "v3" else ("", after)
                target = _say(s, source, utterance.language, context, "v1").target
                options = _options(style, style_options)
                half = _half(utterance, i, style, options)
                count[i] = len(half.forms) if half else _count_forms(
                    s, source, before, after, utterance.language, target, style, options
                )
        while bump := [i for i in count if said.get(i, 0) + 1 < count[i]]:
            said |= {i: said.get(i, 0) + 1 for i in bump}
            plan = build(last.plan.level, twice, speeds, pauses, said)
            if fits(plan):
                return plan
        return None

    speeds, pauses = _diagnose(utterance, context, history, on_miss)
    missed: set[int] = set().union(*(_missed(a) for a in history)) if on_miss == "slow" else set()
    top = max(a.plan.level for a in history)
    repeated = any(a.plan.say_twice for a in history)
    handled = {s.span_index for s in history[0].plan.spans if s.handled}
    again = _repeat_index(utterance, history, handled)
    may_repeat = on_miss == "slow" or context.repeat_requests >= 2

    rungs: list[tuple[Level, bool]] = []
    if context.repeat_requests >= 2 and top < Level.native:
        rungs += [(Level.native, True), (Level.warp, True)]
    rungs += [(level, False) for level in (Level.text, Level.native, Level.warp) if level > top]
    if not can_warp(provider):  # the ladder stops at the stitch rung
        rungs = [r for r in rungs if r[0] is not Level.warp]
    if not repeated and may_repeat:
        best = _best(history).plan.level
        rungs.append((Level(max(best, Level.text)), True))
    # At the top with room left: the same rung again, tighter.
    if last.status is SynthStatus.ok and top > Level.text:
        rungs.append((top, repeated))

    for level, twice in rungs:
        options = [(again if twice else None, speeds, pauses)]
        if twice:
            options.append((None, speeds, pauses))
        if missed:  # milder: work only on what was missed
            only = ({i: v for i, v in speeds.items() if i in missed}, pauses & missed)
            options.append((None, *only))
        for index, sp, pa in options:
            plan = build(level, index, sp, pa)
            if fits(plan):
                return plan
    return None
