# The adaptive layer: design

Written 2026-12-24. Data shapes: `src/voice_ai/adapt/models.py`. Nothing here has been run against a vendor or
heard by a person. Every target number carries one of three labels:

- **measured**: we measured it in this repo or from its data. Only the rate and pause length of amount, date,
  time and quantity are (from `data/norms`, section 2).
- **cited**: a named outside source says it. We read a summary of it, not the full text.
- **assumed**: our starting guess. The dev set (section 7) or the Kaggle prosody norms should replace it,
  never the benchmark's test set. An assumed or cited target is reported but **cannot fail an attempt**.

## 1. The problem

A voice application has to tell someone an amount, a date, a time, a number, a code, a name or an address over
a phone line. One wrong digit fails the whole call. The application gets one request to a text-to-speech
vendor, with controls that act on the whole request if they exist at all. The line then removes most of what is
above about 3.4 kHz and may add noise.

The layer takes an `Utterance` (the application's text with its critical spans marked) and a `ListenerContext`
(channel `wideband`, `phone` or `phone_noisy`; repeat requests so far; slow-pace preference; a cap on length
relative to the plain reading). It returns audio, a `Scorecard` and a `Trace` of every attempt. It does the
least it has to: cheap levers first, a check after each, stop when the checks pass. What it does next depends on
what failed: a **wrong value** is answered by other words, a **failed delivery gate** by the delivery (section 5).

### What goes wrong, by span kind

These are expectations to test, not observations (all **assumed**).

| Kind | How the listener gets it wrong | What should help |
| --- | --- | --- |
| amount | Scale word lost (हज़ार/लाख), similar number words (पच्चीस/पैंतीस/पैंसठ, fifteen/fifty), digits read one by one (the metric cannot see this one, section 4) | Indian number words, pause before the value, slower span |
| date | Month or day swapped, numeric `09/01` read as 1 September, year lost | Month by name, day-month-year order |
| time | Morning/evening lost, साढ़े/सवा/पौने confused, `9.30` read as a decimal | Say the day part, pause before |
| phone | Digit dropped or swapped, group boundary lost, too fast to write down | Groups with pauses, slow digit rate |
| code | Letters confused on a narrow band (B/D/P, M/N, S/F), 0 and O, digits dropped | Groups of 2 to 4, slower, repeat |
| quantity | Unit or number lost (दो/नौ) | Pause before the number |
| name | Unfamiliar name heard as a common one; stops and fricatives blurred | Slower, emphasis, a pause each side |
| address | House or flat number lost in a long run of words | A pause between components, numbers grouped |

## 2. The ladder

| Rung | What it does | Extra money | Extra time | Main risk |
| --- | --- | --- | --- | --- |
| 0 | Vendor's default reading of the application's text | none | none | the problem itself |
| 1 | Text shaping: spoken forms (`voice_ai.text.spoken.say`), grouping, punctuation that draws pauses | about none (longer text bills a few more characters) | one request | the vendor ignores punctuation |
| 2 | Vendor parameters: request pace; or the span as its own request at a slower pace, stitched | +0 to 1 request per piece | requests add up | audible seam, voice drift between requests |
| 3 | Kit warp on the best earlier audio: rate on the span, exact pauses, emphasis | none | CPU: 0.6 to 0.8 s per audio second with WORLD (**measured**, synthetic audio), plus an aligner | artefacts, wrong timings |
| 4 (`say_twice`) | Rung 1 text shaping: **one** value said a second time after a short lead-in, on top of the best plan | a few characters | much longer audio | annoying; breaks the length cap |

`say_twice` is a text lever held back for two or more repeat requests (under `on_readback_miss: slow`, also the
top of the ladder). It is a flag on a `Plan`, not a fifth `Level`.

### Other ways to say a value

`text.spoken.variants` gives, per kind and language, the forms tried in turn when a recogniser misses a value.
The first is the level-1 form. Each is tested to say the same value (500 seeded values per kind and language,
`entities.match`); how natural they sound needs native review.

| Kind | hi-IN, mr-IN, gu-IN | en-IN |
| --- | --- | --- |
| phone, code | own digit words grouped as printed; regrouped (10 digits 5-5, else pairs); English digit words | as printed; regrouped; "double eight", "triple zero" |
| date | words; month name with day and year in figures | words; "ninth of January, two thousand and twenty seven"; figures |
| time | hour and minutes; quarter and half words; "पाँच तीस बजे" | "five thirty in the evening"; "half past five"; "five thirty PM" |
| amount | words; a break after each scale word and before the paise; English words | words; with breaks |
| quantity | words; English words | words only |
| name, address | one form | one form |

### Rung 3 needs word times

`planning.forced_aligner` is off by default: no neural aligner is loaded. Warp then runs only where the vendor
returns times (ElevenLabs, synthetic). Elsewhere (Sarvam) the ladder stops at the stitch rung, one
`word_timings` friction event says so, the benchmark leaves `level3` out for that vendor, and rate and pause
checks, made on times estimated from the signal, are reported and gate nothing. So on Sarvam no delivery gate
can fail: only a recogniser miss (other words) or a repeat request changes anything.

**Where we would push back.** Slowing and pausing are not automatically good. Uchanski et al. (1996) found that
adding pauses to conversational sentences, or uniform time-stretching, *lowered* scores for hard-of-hearing
listeners ([cited](https://profiles.wustl.edu/en/publications/speaking-clearly-for-the-hard-of-hearing-iv-further-studies-of-th/),
search summary only). Digit strings that must be written down are a different task from their sentences, but
the benchmark must be able to show that a lever hurts. That is why each level is also run alone.

### Starting targets on `phone`

Rates are upper bounds: a slower reading passes. `rate = units / (span end - span start - every silence
inside the span)`, so ten digits spoken in 4.0 s with two 0.4 s gaps (4.8 s from start to end) is 2.5
digits/s. Units are digits or characters for phone and code, spoken syllables for the rest.
`models.span_rate` is the only implementation; inner silences are those of 50 ms or more
(`SpanMeasure.inner_pauses_s`).

The table is the fallback. For amount, date, time and quantity, `data/norms/human_norms.json` replaces the rate
and the pause lengths on the plain `phone` context (**measured**: FLEURS readers of encyclopedic text, not
call-centre speech; the pause is the 25th percentile of comma pauses *that were made*). Readers mostly make none
in hi-IN and gu-IN, so that a pause belongs at a value's edge is **assumed**; `norms.pause_gates` says whether a
missed one may fail an attempt. No pause is asked between a value and its unit or particle. Phone, code, name
and address targets, and every adjusted context, stay **assumed**.

An assumed number gates nothing (`SpanTarget.gates`; `Attempt` refuses a gating timing
check on an unmeasured target). On the synthetic voice the reviewer found that base targets failed level 0
for all 120 utterances, so hard gates would have escalated everything. Only a failed gate steers the choice of
delivery lever (under `on_readback_miss: slow`, assumed misses do too).

| Kind | Max rate | Pause before / between groups / after (ms) | Grouping | Label |
| --- | --- | --- | --- | --- |
| phone | 2.5 digits/s | 300 / 400 / 300 | printed parts are not cut (`targets.digit_groups`); else `models.group_sizes(n)`; 10-digit Indian mobiles 3-3-4 | assumed |
| code (digits, letters) | 2.2 digits/s | 300 / 400 / 300 | printed parts are not cut (`targets.digit_groups`); else 4 as 2-2, 6 as 3-3; letters one by one | assumed |
| amount | 4.0 syl/s | 300 / 0 / 250 | number words, never split | assumed |
| date | 4.0 syl/s | 250 / 150 / 250 | day, month, year | assumed |
| time | 4.0 syl/s | 250 / 0 / 250 | day part, then time | assumed |
| quantity | 4.5 syl/s | 150 / 0 / 150 | none | assumed |
| name | 4.0 syl/s, emphasis | 200 / 0 / 200 | none | assumed |
| address | 4.0 syl/s | 250 / 300 / 250 | at commas | assumed |

The only outside number behind these is a vendor's advice to start IVR digit pauses at about 500 ms
([cited](https://docs.vapi.ai/ivr-navigation), search summary only; it concerns dialling tones as much as
speech). Treat 400 ms as **assumed**.

| Context | Change to the `phone` targets (all assumed) |
| --- | --- |
| `wideband` | rates x1.2, pauses x0.7 |
| `phone_noisy` | rates x0.9, pauses x1.15 |
| `slow_pace` | rates x0.85 |
| 1 repeat request | rates x0.85, pauses x1.25 |
| 2 or more | rates x0.75, pauses x1.5, `say_twice` allowed at once, length cap raised |

**Length cap.** `ListenerContext.length_cap` is `max_length_ratio` (1.6) below two repeat requests and
`max_length_ratio_repeat` (3.0) from two on; the application can set either. 1.6 could not hold the top
rung: on the synthetic voice (**measured**, all 120 utterances, approximate 2+ repeat targets) the median
length ratio is 1.60 with no repeat, 2.19 repeating one span (maximum 3.00) and 2.53 repeating all. So
`say_twice` repeats one span: the one the recogniser missed, else the first by the order amount, code, phone,
date, time, address, name, quantity. If the plan is still predicted over the cap, it is made without the
repeat.

### By language

We have no evidence for different rates per language, so hi-IN, mr-IN, gu-IN and en-IN share the numbers
above (**assumed**). Using digits per second, not syllables, keeps the digit kinds comparable. What differs is
the words, which belong to `voice_ai.text.spoken`: `say(kind, value, language, groups=...)`, which joins
digit groups with commas. Its default for a 10-digit number is 5-5; the policy passes `target.grouping` instead.
`target.grouping` is computed from the value's length, so `target_for` takes the value.
Whether 5-5 or 3-3-4 is easier for Indian listeners is a question for the review and the benchmark. The
colloquial clock style and the digit-by-digit amount style are further options for a repeat.

| Language | Code 427913 at rung 1 (needs native review) | Lead-in for `say_twice` (needs native review) |
| --- | --- | --- |
| hi-IN | चार दो सात, नौ एक तीन | दोबारा सुनिए |
| mr-IN | चार दोन सात, नऊ एक तीन | पुन्हा ऐका |
| gu-IN | ચાર બે સાત, નવ એક ત્રણ | ફરી સાંભળો |
| en-IN | four two seven, nine one three | I repeat |

en-IN amounts use lakh and crore. Marathi and Gujarati targets are the ones most likely to be wrong: the
syllable rules in `text/schwa.py` were written for Hindi and Marathi only, and gu-IN counts need checking.

**Digits in English.** Speakers of Gujarati (and the others) often say phone numbers in English digits, and
Indian English says "double eight". Both are offered only after a miss (table in section 2), because the pilot
counted English digits inside an Indic sentence as a misreading when the vendor chose them unasked.

## 3. Realisation per vendor

From `docs/vendors/*.md` and the API pages (all vendor behaviour unverified until a live call).

| Need | Sarvam Bulbul v3 / v4-flash | ElevenLabs v3 | Chirp 3 HD | synthetic |
| --- | --- | --- | --- | --- |
| hi / mr / gu / en-IN | all four documented | all four listed; our live calls were on v4 (hi) and v4 turbo (gu) | hi, mr in our notes; gu, en-IN not recorded | all four (not a real voice) |
| Request pace | `pace` 0.5 to 2.0 | `speed`, unconfirmed on v3; v4 has none | `speakingRate` | `pace` |
| Span pace | none: stitch or warp | none: stitch or warp | SSML `<prosody>`, synchronous only | none (only `pitch_spans`) |
| Pause | punctuation only | punctuation; no `<break>` | SSML `<break>`, or `[pause]` of no fixed length | punctuation |
| Continuity for a stitched span | **none** (13 body fields, read 2026-12-24) | `previous_text`, `next_text` listed; request stitching is documented as unavailable on v3 | none | not needed |
| Seed | none | `seed`, best effort | none found | deterministic |
| Pronunciation | `dict_id`, `enable_preprocessing` | pronunciation dictionaries | SSML `phoneme`, `sub` | none |
| Word timings | **none**: neural aligner or Saaras | character times | **none**: neural aligner | exact |

- **Native pace** applies to the whole request. It is right when most of the utterance is critical, or after a
  repeat request. It costs length everywhere, so the length cap limits it.
- **Stitched span**: synthesise the text before, the span and the text after as separate requests; slow only
  the span **through request pace on its piece, so it can slow a span only where `request_pace` is usable**
  (`models.span_slowing_lever`; otherwise warp, and stitching offers nothing but an exact pause); trim edge
  silence; join with the target pause (which also hides the change of intonation); match
  the span's level to its neighbours within 1 dB; 5 ms fades. Needs no timings. Send continuity fields where
  the row is usable. Never cut inside a word.
- **Warp**: build a `MarkupDoc` from the plan (`rate`, `pause`, `emphasis` tags on shaped offsets) and call
  `warp.apply.apply_markup` with `target_lufs=None`. Needs a `Timing`: the vendor's, else
  `voice_ai.timing.neural.MmsAligner` (its weights are CC-BY-NC, see `docs/research/stack.md`), else the offline
  segmenter. The warp flags stretches outside 0.7 to 1.4x, so the policy asks for no less than rate 0.72.
  That floor means warp often cannot reach a target from the default reading; it gets as close as it can,
  which is acceptable only because unmeasured targets do not gate.
- Every finished file from every condition is loudness-normalised the same way once, at the end. Otherwise a
  warped condition wins or loses on level alone.
- All synthesis goes through `cache.store.cached_synth`, so the cost guard applies.

## 4. Checks

Run in tier order. A failed gate ends the evaluation of that attempt, the last one the budget allows included:
the loop does not pay a recogniser for audio that already failed. When nothing passes, the finished attempts are
then put through every tier to choose among them.

| Tier | Check | How | Cost |
| --- | --- | --- | --- |
| 0 signal | level and true peak; clicks (with stitch joins listed) | `quality.loudness`, `quality.clicks` | CPU, expected under 0.1 s (not measured) |
| 0 signal | total length / plain length against the cap | duration | none |
| 1 timing | rate on the span, `models.span_rate` | `analysis.spans.measure_span` for times and inner pauses | CPU; plus aligner when the vendor gives no times |
| 1 timing | pause before, between groups and after | `analysis.measures.find_pauses(min_s=0.05)` around the span edges | CPU |
| 2 recogniser | simulate the channel, transcribe, `voice_ai.text.entities.match` per span | `voice_ai.channel`, `voice_ai.stt` | a speech-to-text call (Sarvam: about ₹29 per audio hour, under ₹0.05 per utterance) or local CPU |

- Gates: clicks (with `Attempt.joins_s`), level, length cap and span match. Rate and pause checks set
  `gate=target.gates`, so today they are diagnostics.
- At level 0 we do not know how the vendor read the digits, so rate is computed against the spoken form we
  would have sent.
- **A limit of the metric.** `match` accepts an amount heard digit by digit (`1 2 4 5 0 rupees` matches
  12450), and recognisers may also rewrite digit-by-digit speech as one number. So neither the loop nor the
  benchmark catches that level-0 failure. It is checked by listening to a sample, and reported as such.
- `match` also accepts the value anywhere in the transcript, so a wrong first reading with a right second one
  passes. The loop lives with that; the benchmark does not (section 7).

## 5. The loop

```text
attempt 0: level 0 (always; it is the length reference and the fallback)
start rung: 0 repeats -> check attempt 0; 1 repeat or slow_pace -> go to rung 1; 2+ repeats -> rung 2
repeat:
    evaluate(attempt)          # tiers in order
    if passed: stop (passed)
    plan = next_plan(history)  # None -> stop (no_more_alternatives or no_more_levers)
    if it breaks max_attempts, max_cost_inr or max_latency_s: stop
    realise(plan)
choose the best attempt
```

- **A wrong value: other words.** When the recogniser misses a span and the signal gates passed, the next plan
  is the same plan with the next spoken form of each missed span, and nothing else changed (`ShapedSpan.form`).
  A miss on level 0 goes to level 1, which is the first re-phrasing. When the forms run out the loop stops with
  `no_more_alternatives`.
- **A failed delivery gate: the delivery.** A short pause asks for a pause lever, a fast span for a rate lever
  (tightened 15% each further time the same rate gate fails). A recogniser miss never moves pace, stitching or
  warp.
- **Why.** In the pilot the failure was the vendor saying the wrong thing; rewriting values as words fixed much
  of it on ElevenLabs, and slowing did not help a recogniser.
- **The earlier reflex** (a miss tightens the span's rate by 15% and moves up a rung) is
  `planning.on_readback_miss: slow`. The setting is written in every trace and in the report.
- **Cost of the order.** Delivery gates are judged first, so where they fail attempt after attempt no miss is
  ever heard. `norms.pause_gates` (section 2) decides how often that happens.
- **Length.** The policy sets `Plan.predicted_duration_s` from the level-0 duration: scaled by characters
  against the spoken-form text, divided by pace, plus added pauses and span slowing. A plan predicted over
  `context.length_cap` by more than 10% is not realised; an attempt measured over the cap is never chosen
  unless nothing else has audio.
- **Best attempt** when nothing passes: most spans matched, then fewest failed gates, then shortest. Tier 2 is
  run on the remaining unscored candidates before choosing. The loop may return level 0.
- **Determinism.** Same inputs and a warm cache give the same trace. Sarvam has no seed, so a re-recorded run
  will not.

### Offline simulation (tests only)

The synthetic voice plus `MockRecogniser`. For each span let `x` be measured rate / the target's `max_rate`,
`n` the units for digit kinds and `ceil(units / 3)` for syllable kinds, `g` the shortest group pause in
seconds: `p_unit = logistic(-3 + 3(x - 1) + 0.25(12 - snr) - 2g)` and `p_span = 1 - (1 - p_unit)^n`. Scaling
by the target keeps amounts and dates from failing just because syllable rates are larger numbers. The span is
wrong when a uniform number drawn from (utterance, span, seed) is below `p_span`, so a slower reading can
never turn a right answer wrong. The words used do not enter it, so the mock cannot reward a re-phrasing. **This is a simulation. It tests the control logic and nothing about
intelligibility.** Rows carry `simulated=true` and the report refuses to pool them with real rows.

## 6. Capability table and friction events

`CapabilityRow`: provider, model, voice, `need`, `native` (parameter or tag name, or nothing), `verdict`
(`works | ignored | rejected | untested`), range, evidence, date. The policy uses a native control only when
`row.usable_for(language)`: native, `works`, and the language is among those the verdict was measured on.
Otherwise it stitches or warps and records why. A verdict from Hindi and Marathi is not carried to Gujarati or
Indian English; they stay `untested` until probed.

Capability rows govern vendor **parameters and tags**. Text shaping, punctuation included, needs no row: level
1 always sends it. Whether it drew a pause is measured on each attempt; if not, that is a friction event and
the warp is the remedy.

It is filled in two steps. `config/adapt_capabilities.yaml` lists what each API documents, all `untested`. The
probe's `Capability` results then overwrite verdicts: `pace`/`speed` to `request_pace`, `break_ms` to
`exact_pause`. `Capability` carries no language, voice, range or date: take `languages` from the run's
`probe.csv`, the voice from the probe plan, and leave range and date empty if the run does not give them.
Worth adding to the probe: gu-IN and en-IN items, and pace on digit-heavy sentences. Sweeps for seed and
pronunciation settings are cut (no lever uses them). Sarvam's `pace` is relative to each voice's own speed
since 2026-12-23.

A vendor clip, or stitched piece, whose last 10 ms is above -40 dB of its own active level gets a 10 ms
fade-out and a `clean_ending` event: it ended mid-sound (37 of 113 `eleven_v3` clips did, `data/probe`).

A `FrictionEvent` is written each time the realiser wants a control that is not usable: vendor, model, voice,
need, reason (`missing | ignored | rejected | untested`), what the API offers, the workaround, its extra
rupees, latency, CPU seconds and audible risk, and the utterance and attempt. The friction document is
generated from these events joined to the capability table: one section per vendor and need, with counts, cost
totals and probe evidence. An `untested` reason is reported as our gap, not the vendor's.

## 7. Benchmark

`data/bench` holds 120 utterances (30 per language) with 294 critical spans, 9,801 characters as written and
13,843 with spoken forms (**measured** 2026-12-24).

**Dev and test are separate.** Every choice (targets, thresholds, simulation constants, which open-loop level
is best) is made on a dev set, `bench.data.generate(language, n, seed=1000)`. `data/bench` is the test set:
run after those choices are frozen, and nothing is changed in response to it. If something is, the rows are
reported as `split="dev"`. The dev sentences come from templates, so they are easier and more uniform.

| Factor | Values |
| --- | --- |
| Condition | `level0`; `level1`; `level2` (level 1 text + native or stitched); `level3` (level 1 text + warp, no native parameters); `redraw`; `adaptive` |
| Channel | wideband, phone, phone_noisy |
| Vendor | each with a key, plus synthetic for the offline run |
| Language | the four |

A run folder keeps audio only for the chosen attempt of each utterance and condition (16-bit FLAC). Channel
copies are simulated again, identically, when a scorer or `bench export` asks for them.

`level1` to `level3` are open loop: targets applied once with no checks, using the **same channel targets as
`adaptive`**. `say_twice` appears only in `adaptive`, and those rows are flagged. The recogniser that scores
must differ by name, model, and preferably model family, from the loop's; the runner refuses otherwise.

**The lucky-draw control, `redraw`.** A vendor with sampling (Sarvam's `temperature` defaults to 0.6, no
seed) gives a different take each time, and `adaptive` picks among several with a recogniser. `redraw` takes
the best open-loop plan and draws it again and again, through the same loop recogniser, selector, stopping
rules and budget, changing nothing. Draw n is cached in its own store root (`<cache>/draw<n>`), with the same
spend ledger. `level0` output is `adaptive`'s attempt 0.

- **Metric:** share of critical spans the scoring recogniser matches (amounts, dates, times, numbers and codes
  exactly; names and addresses by similarity, so those are also shown apart), with 95% Wilson intervals. **The
  denominator is every span in every condition**: synthesis errors, rejections and unhandled spans count as
  wrong (`BenchRow.counted_correct`). A second table drops spans where either side had no audio.
- **First reading only.** For `say_twice` audio, `correct` is scored on the audio before
  `Attempt.repeat_start_s`; the whole audio is `correct_full`, reported apart.
- **Comparisons.** First fixed on `phone_noisy`; after the pilot (which used 40 test utterances) the clean
  `phone` line became primary and `phone_noisy` secondary (2026-12-24). The report gives both, all kinds pooled, per vendor, exact McNemar on paired spans:
  **A:** `adaptive` against `redraw` (does changing the delivery help beyond text shaping and lucky draws?).
  **B:** `adaptive` against `level0` (the whole system's gain, which includes rewriting digits into words and
  cannot by itself be credited to adaptation). The adaptive claim needs A. Everything else is exploratory.
- **Also:** added duration, cost, latency, attempts and draws per utterance; share that exhaust the budget;
  `transcript`, `heard` and `match_score` on every row, for hand-checking 30 misses per language.
- **Coverage:** `handled` is 100% of the bench by construction (every kind has a spoken form, a target and a
  matcher), so it is no evidence of coverage. The headline is the share of (kind, language) cells, out of 32,
  where `adaptive` matches at least 90% of spans on `phone` with a real vendor and recogniser; cells
  with fewer than 5 spans are marked.

### Money and order of runs

Budget: Rs 1,000. List prices in `config/prices.yaml`; `models.ceiling_chars` gives the worst case (level 0
once, adaptive retries, redraws).

| Step | What | Ceiling |
| --- | --- | --- |
| 1 | Dev set on synthetic and mock | free |
| 2 | Dev set, 24 utterances, one vendor, to pick the best open-loop level | about Rs 30 on Bulbul v3 |
| 3 | Test, Bulbul v3, all 120, `max_attempts=5`, `phone_noisy`, plus level1 to level3 | about Rs 530 of speech |
| 4 | Test, ElevenLabs, first 10 per language (40 utterances, 100 spans), `max_attempts=3`, `level0`, `redraw`, `adaptive` | about 27,000 characters, Rs 210 |

`wideband` and `phone` re-simulate and re-score the audio already made (speech-to-text only), so channel
targets other than `phone_noisy`'s are untested on real vendors. Stitched pieces bill the same characters.
Step 4 comes last and is dropped first; if money runs short in step 3, drop level2 and level3, then use
`max_attempts=3`. Raise `KIT_MAX_SPEND_INR` (default 100) and `KIT_MAX_CHARS_ELEVENLABS` before step 3. Sarvam
needs credit.

### Threats to validity

| Threat | What we do | What remains |
| --- | --- | --- |
| Best-of-N: retries win by luck, not modulation | `redraw` control with the same selector and budget | With a deterministic vendor the control is trivial |
| Tuned on the test set | Dev/test split; test frozen | One author wrote templates and bench |
| Gain comes from text normalisation alone | Comparison A against the best open-loop level | |
| Recognisers like text-to-speech voices and clean digits | Score with a second recogniser; report level 0 to show the headroom; where level 0 is near 100% we claim nothing | Human listeners are the real test. A listening pilot by one person helped find where to look; it is not counted |
| The loop optimises for a recogniser | Different scoring recogniser, noise seed and noise type from the loop's | Both may share training data |
| Simulator is not a phone line | State the chain (band-limit, 8 kHz, G.711, noise); a few real calls if we can make them | Packet loss, handsets, echo untested; no SNR sweep |
| One model family wrote the data, the code and may judge it | Data marked `needs_native_review`; scoring is entity match, not a model's opinion | Sentence style is uniform |
| `say_twice` gives two chances | Primary score is the first reading | A listener does get two chances |
| Digit-by-digit amounts score as correct | Listen to a sample | The metric cannot see it |
| Small samples | About 110 paired spans give 80% power to see 12% fixed against 2% broken; step 4's 100 spans are marginal; do not test per kind | Spans in one utterance are not independent: add a bootstrap over utterances |
| Level differs between conditions | One loudness normalisation for all | |
| Vendors change models | Record model, voice and date; cache every response | |

## 8. Build plan

`models.py` is shared and finished. Each owner tests offline.
`text.spoken`, `text.entities` (`match(kind, value, heard_text, language) -> Match`), `channel.sim`
(`simulate`, `PRESETS`), `stt.registry.get_transcriber`, `analysis.spans.measure_span`, `bench.data` and
`timing.neural` now exist. **Read the real signatures before building.** `gate=False` ablations are cut.

| Owner | Files | Public API | Acceptance test |
| --- | --- | --- | --- |
| Policy | `adapt/targets.py`, `capabilities.py`, `policy.py`, `config/adapt_*.yaml`, `tests/adapt/test_policy.py` | `target_for(kind, value, language, context) -> SpanTarget`; `load_capabilities(probe_dir=None).lookup(provider, model, voice, need) -> CapabilityRow`; `make_plan(utterance, context, level, caps, provider, model, voice="default", say_twice: int \| None = None, baseline_s: float \| None = None) -> Plan` (`say_twice`: index of the span to repeat); `next_plan(utterance, context, history: list[Attempt], caps, provider, model, voice="default") -> Plan \| None` | For every bench utterance x language x level: a valid `Plan`, every span present. At levels 1 to 3 offsets slice to the spoken form; level 0 text is the source text, offsets are the utterance's, no groups. A row not `usable_for` the language is never used natively; `next_plan` never repeats a plan and ends within 5 |
| Realise | `adapt/realise.py`, `friction.py`, `tests/adapt/test_realise.py` | `realise(plan, utterance, *, provider, model, voice, caps, attempt_index, out_dir, store=None, guard=None, previous: tuple[Attempt, Timing \| None] \| None = None, draw=0) -> tuple[Attempt, Timing \| None, list[FrictionEvent]]`; fills `joins_s`, `repeat_start_s` | On synthetic: stitched span's `span_rate` within 10% of the request; warp pauses within 30 ms; no clicks at joins; every non-usable need yields exactly one friction event; a rejected request gives a failed `Attempt`, not an exception |
| Checks and loop | `adapt/checks.py`, `loop.py`, `sim.py`, `tests/adapt/test_loop.py` | `evaluate(attempt, utterance, context, timing, baseline_s, recogniser, seed) -> Scorecard`; `adapt(utterance, context, *, provider, model, voice="default", caps, recogniser, budget=Budget(), out_dir, store=None, guard=None, only_plan: Plan \| None = None) -> AdaptResult` (`only_plan` is `redraw`); `MockRecogniser` | Offline: a clean case stops at attempt 0 or 1; missed timing targets alone never escalate; a noisy case escalates in order and improves the mock score; `only_plan` changes nothing but `draw`; each budget limit stops with its `StopReason`; the trace round-trips; the recogniser is skipped after a failed gate |
| Bench and report | `adapt/bench_run.py`, `report.py`, `tests/adapt/test_bench.py` | `run_bench(items: list[Utterance], vendors: list[VendorRef], channels: list[Channel], conditions: list[Condition], loop_recogniser, scorer, out_dir, split="test") -> Path` (resumable `rows.jsonl`, `traces.jsonl`); `write_report(run_dir, out_dir)`; `write_friction(run_dir, out_path)` | Offline run on a few items: one `BenchRow` per span x condition x channel, errors included; rerun adds nothing; same-named recognisers are refused; a `say_twice` row's `correct` ignores the second reading; Wilson and McNemar match hand-worked values; simulated rows are labelled |

`Recogniser` (in `models.py`) is `name`, `simulated`, `transcribe(audio_path, language) -> Transcript`, so
speech-to-text cost and latency reach `Scorecard.stt_cost_inr` and `stt_latency_ms`; `Attempt.total_cost_inr`
is what `max_cost_inr` sums. The loop owner writes the adapter over `voice_ai.stt`. A mock may also offer
`expect(audio_path, plan, spans: list[SpanScore], snr_db)`, which gives it the truth and the measured rate and
pauses. Until `policy.py` and `realise.py` land, the loop and bench owners stub them.

## 9. Out of scope

- Streaming or barge-in; this is for prompts built a sentence at a time, and latency is only reported.
- Changing what is said: no added weekday, no NATO-style spelling of names, no rewording.
- Pitch control, emotion, singing, training or fine-tuning any model.
- Detecting the channel or a repeat request from call audio: the application passes them in.
- Personalisation across calls.
- Any claim about human comprehension before people have listened.
