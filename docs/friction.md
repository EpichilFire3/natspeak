# Saying critical values on a phone call: what the speech APIs make hard

For an engineer about to build this on these APIs.

**The short version**

- **Send values as words, not digits.** Every model misread some typed values. Sent again as words, 32 of 33 misread
  values came back right on the current models, and 1 was unclear.
- **The current models fail in different places.** ElevenLabs `eleven_v4` reads Hindi, Marathi and Gujarati values well but
  reads Indian English dates month first. Sarvam `bulbul:v4-flash` reads Indian English well but drops AM and PM and
  mixes in English in the other three.
- **Speed works on Sarvam only, for the whole request.** ElevenLabs accepts `speed` and ignores it.
- **No model called lets you set the length of a pause, or slow one value.** Sarvam gives no timings to repair the audio with.
- **On 120 call lines the two newer models were heard right in most values as typed**: 266 of 294 on `bulbul:v4-flash`, 275 on
  `eleven_v4`. Rewriting was no measurable gain on either (259 and 281). On `bulbul:v4-flash` this is the 24 December
  benchmark with style v1. The 29 December evaluation of natural speech (style v3) found 14.6 % of values not heard as
  written against 7.8 % in natural speech (`out/bench/evalset-v4flash/RESULT.md`).
- **What is left is how values are said** (section 4, exploratory). Both Sarvam models said paise as a decimal in 16 of 16
  amounts. The clock word was doubled in 12 of 23 times on `bulbul:v4-flash` and 19 of 23 on `bulbul:v3` and on `eleven_v4`.
  `eleven_v4` read English slash dates month first, 6 of 6. Rewritten: 0 of each. The score counts most of these as heard,
  except the dates.
- **A read-back loop added nothing measurable on any of four models.** On the older `eleven_v3` (40 lines) rewriting alone took 53 of
  100 values to 94, so there was nothing left for a loop to catch.

Google speech was probed lightly on 24 December (8 readings) and removed from the project on 27 December. Its raw rows
stay in `data/probe/`.

## 1. What was tested

**Use case.** A voice application says an amount, date, time, phone number, code or name on a call in Hindi, Marathi,
Gujarati or Indian English. The listener must get the value right.

**When.** 24 December 2026, live APIs. All text is invented.

| Model | Voice | Probe clips | Pilot clips |
| --- | --- | --- | --- |
| Sarvam `bulbul:v4-flash` (current) | default (`shubh_enhi_ads`) | 244, then 46 | none |
| Sarvam `bulbul:v3` | default (`shubh`) | 244 | 120 (40 call lines, 3 conditions) |
| ElevenLabs `eleven_v4` (current) | `21m00Tcm4TlvDq8ikWAM` | 80, then 72 | none |
| ElevenLabs `eleven_v3` | same | 113 | 60 (20 call lines, 3 conditions) |

Benchmarks later the same day ran four models on call lines, each in four versions: `bulbul:v4-flash`, `bulbul:v3` and
`eleven_v4` on the same 120 lines (30 a language, 294 values), and `eleven_v3` on the first 40 of them (100 values), as a
stress case on an older model (`out/bench/test-*/report/report.md`). They are separate experiments, one voice each, and no
test was made between them. Their figures are marked "benchmark" below. The others are from the probe or the pilot. The
pilot's 40 lines are among the 120, and for Sarvam their as-typed audio is the same, so the two are not independent. On
`eleven_v3` the pilot had used 13 of the 40 lines. The matcher was corrected after the `bulbul:v3` clips were made and before
any was scored. A last check ran the delivery levers on 20 lines (3.7).

"Then" is a second run the same day, on value readings only. The three pilot conditions are the text as typed, slowed, and
rewritten as words. A further 83 Sarvam clips tried `enable_preprocessing`.

**How to read every number here.** Unless a line says otherwise it is from 24 December 2026, with the voice in the table
above, **one take, transcribed by a recogniser, not checked by a person**.

- "Heard" means what a speech recogniser wrote: Sarvam Saaras v4 in `verbatim` mode for single readings, two of three
  recognisers for the pilot (`docs/judges.md`). A recogniser can be wrong. Nothing here shows what helps a person.
- One voice per model. The ElevenLabs voice is the example ID from the API reference, not one chosen for Indian languages.
- Cells are small. **Thin** means fewer than five clips.

**Grades.** *Wrong*: a listener could not recover the value (another number, a date as bare digits whose day and month could
be swapped, a lost AM or PM). *Odd*: recoverable, but not as a native speaker would say it. *Correct*: the rest. Given by
hand from transcripts, by one rule for all models (`data/probe/findings.md`, section 3). No native speaker has checked them.

## 2. Need by model

**obeyed**: asked for and measured. **ignored**: accepted, no measured effect. **rejected**: refused with an error.
**none**: not offered. **untested**: documented, not tested.

| Need | bulbul:v4-flash | bulbul:v3 | eleven_v4 | eleven_v3 |
| --- | --- | --- | --- | --- |
| Speed of the whole request | obeyed: 0.7→0.75, 1.3→1.34 (n=16 each) | obeyed: 0.7→0.69, 1.3→1.33 (n=16 each) | ignored: 0.7→0.99, 1.2→1.00 (n=8 each) | ignored: 0.7→0.98, 1.2→1.00 (n=8 each; weaker result) |
| Speed of one span | none | none | none | none |
| Pause of a chosen length | none | none | none | none |
| Pause from punctuation: median ms over the six marks (with no mark) | 226–544 (0), n=12 per mark | 251–416 (0), n=12, uneven by language | 105–504 (146), n=4, thin | 15–725 (10), n=5, uneven |
| Emphasis on a span | none (the guide lists `!` for a sentence; untested) | none | untested: audio tags | untested: audio tags |
| Context for a stitched span | none | none | accepted, HTTP 200 (1 request); effect untested | rejected: HTTP 400 (3 of 3) |
| Word or character timings | none (0 of 244) | none (0 of 244) | characters (80 of 80) | characters (113 of 113) |
| Number normalisation switch | ignored: `enable_preprocessing` (16 readings) | ignored: same (48 readings, 19 lines) | ignored: `apply_text_normalization`, 0 of 10 misreadings changed | untested: same field |
| Pronunciation control | untested: `dict_id` | untested: `dict_id` | untested: dictionaries, IPA | untested: dictionaries |
| Repeatable output | none (`temperature` 0.01: 0 of 2 pairs identical) | none (same) | untested: `seed` | `seed` ignored: 0 of 2 pairs identical (documented as best effort) |
| Pitch and loudness | obeyed (4 sentences, thin) | obeyed (4, thin) | none as numbers | none as numbers |

Speed figures are achieved speed: speaking time at default divided by speaking time with the parameter, pauses of 150 ms or
more removed.

## 3. By need

### 3.1 The value is said correctly

**Want.** `₹12,450`, `09/01/2027`, `6:30 PM`, `482913` and `KB47D9` said in the sentence's language, with nothing lost.

**Get.** Plain text in, the vendor's own reading out. Short one-value sentences, switches at their defaults,
correct / odd / wrong:

| Model | 12 standard values, 4 languages | 23 harder values |
| --- | --- | --- |
| bulbul:v4-flash | 32 / 10 / 6 of 48 | 16 / 6 / 1 |
| eleven_v4 | 45 / 2 / 1 of 48 | 16 / 3 / 4 |
| bulbul:v3 | 32 / 10 / 6 of 48 | not run |
| eleven_v3 | 7 / 8 / 9 of 24 (6 values) | not run |

Harder: paise, a time with its own clock word, toll-free numbers, a four-digit code, dates with day and month both under 13.

By language, both sets together:

| Model | hi, mr, gu | en |
| --- | --- | --- |
| bulbul:v4-flash | 29 / 15 / 7 of 51 | 19 / 1 / 0 of 20 |
| eleven_v4 | 48 / 3 / 0 of 51 | 13 / 2 / 5 of 20 |

**The vendors' switches fixed nothing measured.** Sarvam's `enable_preprocessing` (default off) was turned on for all 48
`bulbul:v3` readings, 16 of the 48 on v4-flash and 19 pilot lines: every fault stayed (`data/probe/preprocessing.csv`).
ElevenLabs' `apply_text_normalization: "on"` changed none of the 10 items `eleven_v4` misread.

**Workaround.** Rewrite each value as words in the target language before sending (`natspeak.text`).

| Evidence for rewriting | As typed | As words |
| --- | --- | --- |
| eleven_v4, misread one-value sentences | 0 of 10 correct | 10 of 10 |
| bulbul:v4-flash, misread one-value sentences | 0 of 23 correct | 22 of 23, 1 unclear |
| eleven_v3, call lines, clean audio | 25 of 41 heard | 38 of 41 |
| eleven_v3, call lines, simulated phone line | 23 of 41 heard | 33 of 41 |
| bulbul:v3, call lines, clean audio | 67 of 79 heard | 68 of 79 |
| bulbul:v3, call lines, simulated phone line | 63 of 79 heard | 66 of 79 |

The call lines are scored by two of three recognisers (both of two in English). They gave no measurable gain on Sarvam: 26
values gained and 22 lost over three channels, p 0.67. That scoring cannot see Sarvam's faults: it accepts paise as
decimals and a time without AM or PM.

**Benchmark on `bulbul:v3`** (measured; 120 lines, 294 values, simulated phone line, two of three recognisers). Matching is
strict: a time needs its half of the day and a date its month.

| Version | Heard | Against as typed |
| --- | --- | --- |
| As typed | 236 (80.3%) | |
| Rewritten as words, one take | 247 (84.0%) | no difference: +34 -23, p 0.18 (exploratory) |
| Rewritten, up to three takes | 250 (85.0%) | no difference: +33 -19, p 0.07 (exploratory) |
| Adaptive: rewritten, read back, missed value re-phrased | 253 (86.1%) | gain: +33 -16, +5.8 points [+1.4, +10.1], p 0.021 |

- Adaptive against up to three takes: +6 -3, p 0.51, no difference. By the rule set beforehand, the credit goes to
  rewriting and not to the read-back loop.
- With babble at 10 dB, rewriting with one take gained: 203 to 224 of 294, +7.1 points, p 0.011 (exploratory).
- The gain is weak evidence. Without Whisper in the panel it is not proven (+35 -26, p 0.31). A reading of the 122 distinct
  misses (not blind, not by a native speaker, from transcripts) called 68 recogniser errors, 29 matcher errors, 23 vendor
  faults and 2 unclear. Only 4 of the 33 values gained replaced a vendor fault.
- The score still lets most faults of form through. Section 4 counts them apart.

**Benchmark on `bulbul:v4-flash`** (measured, same rule, simulated phone line, 294 values):

| Version | Heard | Against as typed |
| --- | --- | --- |
| As typed | 266 (90.5%) | |
| Rewritten as words, one take | 259 (88.1%) | no difference: +18 -25, p 0.36 (exploratory) |
| Rewritten, up to three takes | 261 (88.8%) | no difference: +18 -23, p 0.53 (exploratory) |
| Adaptive | 261 (88.8%) | no difference: +18 -23, -1.7 points [-5.8, +2.4], p 0.53 |

- The run could have shown a true gain of about 9 points, 8 times in 10. Adaptive against up to three takes: +1 -1, but the
  audio differs in only 4 lines, so the loop's own worth was almost not tested.
- The card had predicted a gain from rewriting, and a larger one than on `bulbul:v3`. Neither was supported. The probe's wrong
  times were a lost AM or PM, which these lines cannot show, and decimal paise count as heard.

**Benchmark on ElevenLabs** (measured, same rule, simulated phone line):

| Version | eleven_v4, 294 values | Against as typed | eleven_v3 (older), 100 values | Against as typed |
| --- | --- | --- | --- | --- |
| As typed | 275 (93.5%) | | 53 | |
| Rewritten as words, one take | 281 (95.6%) | no difference: +12 -6, p 0.24 (exploratory) | 94 | gain: +43 -2, p < 0.001 (exploratory) |
| Rewritten, up to three takes | 278 (94.6%) | no difference: +12 -9, p 0.66 (exploratory) | 94 | gain: +43 -2, p < 0.001 (exploratory) |
| Adaptive | 278 (94.6%) | no difference: +12 -9, p 0.66 | 94 | gain: +43 -2, p < 0.001 |

- `eleven_v4`: the run could have shown a true gain of about 6 points, 8 times in 10. The one clear effect is on Indian English
  dates: 3 of 9 heard as typed, 9 of 9 rewritten (+6 -0, p 0.031, small sample, expected beforehand). All six are slash dates.
- `eleven_v3`: the gain holds with any one recogniser left out, and all of it comes from rewriting. In a reading of the 47
  misses as typed (not blind, not by a native speaker, from transcripts), about 37 look like the voice.
- Adaptive against up to three takes: 0 and 0 on both. On `eleven_v4` the audio differs in only 6 lines, and on `eleven_v3` in 1
  of 40, so the loop's own worth could not be tested on `eleven_v3` and almost not on `eleven_v4`.

**What it costs.**
- No extra request. CPU not measured; expected to be negligible (estimate).
- More characters billed: +52% on the 20 ElevenLabs call lines (1,624 to 2,462). More than double on one-value sentences: 623
  to 1,338 over 33.
- Speech length, pilot: median +0.09 s on `bulbul:v3` (40 lines), 0.00 s on `eleven_v3` (20 lines).
- Speech length, benchmark: median +15.9% on `bulbul:v3`, 90th percentile +31.6% (120 lines). The benchmark's rewriter also
  puts commas around each value (237 commas against 79 in the pilot, on the same 40 lines). That is the likely reason; the
  commas were not tested apart from the words.
- Benchmark cost per line on `bulbul:v3`, list price: INR 0.245 as typed, 0.356 rewritten, 0.546 with up to three takes,
  0.485 adaptive. The last two include speech-to-text and leave out the as-typed clip they need for reference.
  `bulbul:v4-flash`: 0.163, 0.238, 0.365 and 0.368. `eleven_v4`: 0.621, 0.903, 1.217 and 1.204. `eleven_v3`: 0.634, 0.940,
  1.065 and 1.066.
- Rewritten lines on `bulbul:v4-flash`: median +9.2% longer (120 lines). On the ElevenLabs benchmarks: median +9.9% longer
  on `eleven_v4` (120 lines), +12.8% on `eleven_v3` (40).
- **A kit fault: a rewritten value can run into the next word.** In gu-b28 the code ends "two two" before છે ("is", close to
  "six") and two recognisers wrote "00226". In hi-b30 it ends "two nine" before साथ (close to "seven") and one wrote "297".
  Both codes were heard as typed on the phone line and lost when rewritten (`eleven_v4`). One recogniser made the same slip
  once in each line with the text as typed, so rewriting is not the only cause. Not fixed.
- The rewriter can introduce its own errors. It dropped `वाजता` from a Marathi time and changed `दुपारी` to `संध्याकाळी`. Its
  word lists have had no native review.
- You need to know the value's type. `3663` as a code and as a quantity are read differently.

**Noise is a separate problem.** With babble at 5 dB, Whisper alone heard 1 of 79 values on `bulbul:v3` and 11 of 41 on
`eleven_v3`, and neither rewriting nor slowing changed that. At 10 dB, by two of three recognisers, rewriting helped
`eleven_v3` (19 to 31 of 41) and did nothing for `bulbul:v3` (29 and 29 of 79).

### 3.2 Slow down

**Get.** Sarvam `pace` works. Mild steps are less reliable (4 clips per cell, thin): 1.15 gave 1.04 on v4-flash in Indian
English and 1.07 on v3 in Gujarati, and 0.85 gave 0.94 on v3 in Hindi.

ElevenLabs `speed` returns 200 and does nothing measurable. The `eleven_v4` model page says it has no speed slider; the API
does not say so when you send one. On `eleven_v3` in the pilot, `speed` 0.8 gave 0.975 times the default duration (20
lines). 14 of the 44 `eleven_v3` speed clips stop in mid-sound (3.8); without them the result is still flat, with n=4 per
value.

**Workaround.** Use `pace` on Sarvam. On ElevenLabs, stretch the audio afterwards (3.7).

**What it costs.** `pace` 0.8 on `bulbul:v3` made lines 1.247 times as long (median +1.8 s, 40 lines). The recognisers did
not hear more values: 18 gained and 28 lost over three channels, p 0.18. Whether people find slowed speech easier was not
tested. On ElevenLabs the API does not serve this need directly.

### 3.3 Slow down only the number

**Get.** Nothing on the four models called. `pace` and `speed` act on the whole request.

**Workaround A: stitch.** Send the text before, the value and the text after as three requests. Slow the middle one with
`pace`, trim silences, join with a chosen pause, fade 5 ms. This works only where request pace works (Sarvam).

- Three requests instead of one. Same characters billed.
- Latency: about three times one request if sent in series. From the medians, about 1.1 s on `bulbul:v4-flash` and 1.7 s on
  `bulbul:v3` (estimate).
- Audible risk: a value requested alone started 4.7, 9.7 and 7.7 semitones higher than the preceding piece ended
  (`eleven_v3`; Hindi, Gujarati, English; 3 joins, thin). No unbroken reading was compared. For Sarvam's seam see 3.7.

**Workaround B: warp** the audio afterwards (3.7).

### 3.4 Pause where you want, for as long as you want

**Get.** Punctuation, with a length that depends on model, language and mark. Median ms, hi / mr / gu / en:

| Mark | bulbul:v4-flash | bulbul:v3 | eleven_v4 | eleven_v3 |
| --- | --- | --- | --- | --- |
| comma | 312 / 227 / 225 / 225 | 0 / 320 / 322 / 400 | 490 / 415 / 432 / 257 | 325 / 592 / 277 / 394 |
| full stop or danda | 267 / 265 / 265 / 232 | 245 / 347 / 253 / 233 | 497 / 650 / 510 / 460 | 554 / 587 / 1050 / 994 |
| line break | 552 / 545 / 525 / 542 | 0 / 670 / 650 / 0 | 277 / 20 / 190 / 0 | 190 / 245 / 0 / 15 |

Measured on the audio, not by a recogniser's reading. Sarvam has 3 sentences per language; ElevenLabs 1 (2 for Hindi on v3).
Every per-language cell is thin.

A listening pilot by one person helped find where to look. The faults in speed, pauses and digit groups
come mostly from this project's own text and settings, not from the vendor. No model called lets you set the length of
a pause before a value or inside a code.

What was most dependable:
- `bulbul:v4-flash`: a line break, 520–597 ms on all 12 clips.
- `bulbul:v3`: full stop or danda, 125–435 ms, never zero (12 clips). A Hindi comma or line break usually drew nothing.
- ElevenLabs: full stop or ellipsis. A line break does little. Two commas are no longer than one.

For scale, human readers who pause at a comma pause a median 260–360 ms, and often do not pause: 30% of commas are followed by
a pause in Gujarati, 69% in Marathi. This is read speech from FLEURS and Common Voice, not calls (`data/norms/`).

**Benchmark: a comma does not always draw a pause.** The kit counts an event each time it put punctuation in a code or a
date and no pause came: 28 events in 9 of 120 lines on `eleven_v4`, and 24 in 8 of 40 lines on `eleven_v3`. An event is
counted per version and take, so events are not separate lines. On both Sarvam models there were 0 events, but it returns no
word times, so the kit had nothing to measure a pause with.

**Workaround.** Punctuation for an approximate pause: no extra cost, no guarantee. Stitching or warping for a chosen length.
With word timings off by ±30 ms, the project's pause cutting had 7.5 ms median pause error and 0 clicks in 504 cuts. That was
on a synthetic voice. On vendor audio it was checked on 20 lines only (3.7).

### 3.5 Know where the words are

**Get.** ElevenLabs returns character times on every answer (193 of 193). Sarvam returns none (0 of 488).
Sarvam's WebSocket documentation shows no word times either.

**Workaround.** A second step: a forced aligner, or speech-to-text with word times.
- Aligner: the default weights (`MMS_FA`) are CC-BY-NC, so not for commercial use. CPU time not reported here.
- Sarvam speech-to-text: ₹0.49 a minute, billed per second, plus one request. It timed each spoken digit (seen on one clip).

### 3.6 Emphasis and pronunciation

No probe of either. ElevenLabs audio tags, dictionaries and IPA, and Sarvam `dict_id` and `!`, are documented and untested.

### 3.7 Changing the audio afterwards (warp)

The project's fallback for rate, pause and emphasis on a span. It needs timings (3.5).

| Cost | Value |
| --- | --- |
| CPU, WORLD | 0.57–0.77 s per audio second (3 synthetic clips, loaded laptop, rough) |
| CPU, PSOLA | 0.11–0.24 s per audio second (2 synthetic clips) |
| Range | stretches outside 0.7–1.4 times are flagged; the policy asks for no slower than rate 0.72 |
| Audible risk | artefacts and wrong cuts. Nobody has listened to it on vendor audio |

It suits cached prompts better than streaming.

**Do the levers do what they are asked on vendor audio?** Checked on 20 lines, 5 a language, one take each, against a rule
written first (the rule and the result file are not in this repository). Asked: 300 ms before a value, 200 ms after it, and the value 15% longer.

| Lever | Verdict | Pauses within 50 ms | Value 10 to 20% longer | Value still found |
| --- | --- | --- | --- | --- |
| ElevenLabs `eleven_v4`, warp, pauses | pass | 39 of 39 edges | | 20 of 20 |
| ElevenLabs `eleven_v4`, warp, slower value | **fail** | | 20 of 20, median 15.0% | 20 of 20 |
| ElevenLabs `eleven_v4`, warp, both | pass | 38 of 39 edges | 19 of 20, median 15.0% | 20 of 20 |
| Sarvam `bulbul:v3`, stitch, pauses | pass | 39 of 39 edges | | 20 of 20 |

- **The fail is probably a false alarm:** one point in one clip passed a loose click measure that 5.2% of 936 untouched word
  edges also pass. The kit's own click check found nothing. The rule stands, so it counts as a fail.
- **The warp pass is easier than it looks.** At 26 of the 39 edges the voice had already paused long enough. At the 13 where the
  lever had work to do, all 13 were within 50 ms for pauses alone and 12 of 13 with both.
- **Sarvam returns no word times**, so there only stitching and `pace` can be used. `pace` 0.8 on 40 pilot lines gave a
  median length ratio of 1.21 to 1.30 by language (1.25 is nominal), with single lines from 0.91 to 1.67. Each pair is two
  takes, so this mixes the setting with take-to-take change.
- At the stitched joins the level jumps by a median of 6.0 dB before the value and 3.9 dB after it, against 3.2 dB across the
  voice's own pauses.
- **This shows that the levers hit their targets. It does not show that they help a listener.**

### 3.8 Audio that ends cleanly

In the probe, 37 of 113 `eleven_v3` clips end at speaking level with no decay, with HTTP 200 and no warning. No other model
did this: 0 of 80 on `eleven_v4`, 0 of 488 on Sarvam. Measured on the signal. The nine flagged value
readings still transcribe to the last word, so it may be a missing fade and not lost speech.

**Benchmark.** `eleven_v3`: 27 of 40 clips as typed and 31 of 40 rewritten end mid-sound. `eleven_v4` and `bulbul:v4-flash`:
0 of 120 in every version. On `eleven_v3` the endings do not explain the lost values: as typed, 36 of 68 values were heard
in those clips and 17 of 32 in the others.

**Workaround.** Check the last frames and add a fade.

### 3.9 Test it

- **Same request, different audio**, on every model tested for repeats. Duration varied by a median 15% on `bulbul:v4-flash`
  and 19% on `bulbul:v3` (6 sentences, 3 takes each), 2% on `eleven_v4` and 8% on `eleven_v3` (2 sentences each, thin). Cache
  what you approve. Do not assume a length or rate check holds for the next call.
- **Quotas.** Groq Whisper allows 100 requests a day (seen in its limit header).
- **Failed calls.** In our ledger of calls (not in this repository) all 3,101 calls sent ended in an answer (1,880
  speech, 1,213 speech-to-text) or a refusal (8). No call was left without an answer and no unreadable answer was saved.
  The refusals were 4 on ElevenLabs (`previous_text` and `next_text` on `eleven_v3`, 3; `language_code: "en-IN"` on
  `eleven_v4`, 1) and 4 on Google speech at its quota limits. The pilot's calls are outside this ledger. The two
  OpenRouter scoring ledgers hold 3,484 rows, all answered.
- **Kaggle** (used for scoring, not a speech API): 30 GPU-hours a week and two GPU sessions at once for the account.
- **One recogniser is not a judge.** On 34 FLEURS clips chosen for digits, word error rate (hi / mr / gu) was 27.8 / 82.4 /
  55.9% for `whisper-large-v3` and 21.5 / 24.7 / 22.7% for IndicConformer. Two of three still miss about 7% of values
  spoken correctly on clean audio (10 of 135; `docs/judges.md`).
- **Latency** per short request, one machine, one at a time, median / 90th percentile: `bulbul:v4-flash` 383 / 808 ms (244),
  `bulbul:v3` 572 / 1074 (244), `eleven_v4` 1695 / 2765 (80), `eleven_v3` 1427 / 2397 (113).

## 4. Values read wrongly or oddly by default

"Heard" is Sarvam `saaras:v4` verbatim, one take each, 24 December 2026, voices as in section 1. No count here rests on a
person hearing the clips. "As words" is what was sent instead, and the result on the same recogniser. "Not checked"
means no transcript of a rewrite.

### ElevenLabs `eleven_v4`

71 one-value readings: 61 correct, 5 odd, 5 wrong.

| Lang | Sent | Heard | Fault | As words |
| --- | --- | --- | --- | --- |
| en | `09/01/2027`, `06/02/2027`, `05/04/2027`, `09/10/2027`, `08/09/2027` | "September first", "June second", "May fourth", "September tenth", "August ninth" | wrong: another day, month read first, 5 of 5 | `ninth January twenty twenty seven`: correct, 5 of 5 |
| en | `23/11/2027` | "November twenty third" | odd: month first, but no other date fits | `twenty third November...`: correct |
| en | `₹3,07,500` | "three hundred seven thousand five hundred" | odd: not "three lakh seven thousand" | `three lakh seven thousand five hundred rupees`: correct |
| hi, mr, gu | `शाम 5:55 बजे`, `रात्री 9:05 वाजता`, `સાંજે 7:45 વાગ્યે` | पचपन मिनट बजे | odd: clock word doubled, 3 of 3 in short sentences | `शाम पाँच बजकर पचपन मिनट`: correct, 3 of 3 |
| gu | `₹2.35 લાખ` (call line) | બે પોઈન્ટ ત્રણ પાંચ લાખ રૂપિયા | odd: "two point three five lakh" | not checked |

`apply_text_normalization: "on"` gave the same readings, 10 of 10. `language_code: "en-IN"` is refused with HTTP 400. The
hyphens of `MH12-PN-0086` are spoken in all four languages (counted correct). Paise, toll-free numbers, codes and OTPs were
right in all four languages. Five call lines that `eleven_v3` had misread were sent too: 11 of their 12 values were right,
among them a `रात्री 9:05 वाजता` with no doubled clock word.

#### Counted on the benchmark (`eleven_v4`, exploratory)

120 call lines, clean audio, by the rule and the list used for `bulbul:v3` below: at least two of three recognisers show the
fault. The rows above are from the probe, a smaller sample graded by hand from Saaras alone.

| Fault, text as typed | Values with it | Rewritten | Earlier, smaller sample |
| --- | --- | --- | --- |
| Slash date said as another day (month first), en | 6 of 6 | 0 of 6 | 5 of 5 (probe) |
| The same, hi, mr, gu | 0 of 13 | 0 of 13 | 0 of 9 (probe) |
| Clock word doubled, times not on the hour | 19 of 23 (hi 8 of 8, mr 3 of 7, gu 8 of 8) | 0 of 23 | 3 of 3 (probe) |
| "Point" before lakh or crore | 6 of 7 | 0 of 7 | 1 of 1 (gu) |
| Code of digits only read as a quantity (gu) | 1 of 13, 3 unclear | 0 of 13, 6 unclear | |

- "Point" is 7 of 7 by eye: one Marathi transcript has बिंदू, a word not on the list. The list was not changed.
- **Looked for and found 0 times:** paise as a decimal (0 of 16); half of the day lost (0 of 33, not testable for AM and PM,
  as on Sarvam); English digits in codes with letters (0 of 19, 11 unclear), in codes of digits only (0 of 10) and in phone
  numbers (0 of 24, 13 unclear); month not named (0 of 19); phone read as numbers (0 of 32, 22 unclear); part of a code with
  letters read as a quantity (0 of 25, 17 unclear); English "rupees" (0 of 36); house number digit by digit (0 of 6, 2
  unclear); dollars (0 of 46); Hindi clock word in Marathi (0 of 8).

### Sarvam `bulbul:v4-flash` and `bulbul:v3`

71 one-value readings on v4-flash: 48 correct, 16 odd, 7 wrong. 48 on v3: 32, 10 and 6. With `enable_preprocessing` on, every
fault that was repeated was still there, except that one Gujarati code and one English code became unclear.

| Lang | Sent | Heard | Fault, v4-flash | Fault, v3 | As words, on v4-flash |
| --- | --- | --- | --- | --- | --- |
| hi, mr, gu | `6:30 PM`, `11:45 AM` | समय छः बजकर तीस मिनट है | wrong: AM/PM lost, 6 of 6 | same, 6 of 6 | `शाम छह बजकर तीस मिनट`: correct, 6 of 6 |
| hi, mr, gu | `KB47D9`, `MH12-PN-0086` | कोड के बी फोर सेवन डी नाइन है | odd: digits in English, 6 of 6 | same, 6 of 6 | `K B चार, सात D नौ`: correct 5 of 6, 1 unclear |
| mr, gu | `₹12,450`, `₹3,07,500` | ...पन्नास रुपीज आहे; ...રૂપીસ છે | odd: English "rupees", 4 of 4 | same, 4 of 4 | `...पन्नास रुपये`: correct, 4 of 4 |
| hi, mr, gu, en | `₹8,975.50`, `₹2,344.75`, `₹1,013.30`, `₹6,215.15` | पचहत्तर दशमलव पाँच रुपये; "point one five rupees" | odd: paise as decimals, 4 of 4 | same, 7 of 7 in call lines | `...रुपये पचास पैसे`: correct, 4 of 4 |
| mr, gu; hi | `रात्री 9:05 वाजता`, `સાંજે 7:45 વાગ્યે`; `शाम 5:55 बजे` | पाच मिनिटे वाजता | odd: clock word doubled in mr and gu, right in hi (1 clip each) | doubled 10 of 11 in call lines | `नऊ वाजून पाच मिनिटे`: correct, 2 of 2 |
| gu | `09/10/2027ના` | શૂન્ય નવ બાય દસ બાય બે હજાર સત્તાવીસ | wrong: "zero nine by ten by", month not named (1 clip) | same (1 clip; Whisper agrees) | `નવ ઑક્ટોબર બે હજાર સત્તાવીસના`: correct |
| gu | `₹2.35 લાખ` | બે દશાંશ ત્રણ પાંચ લાખ રૂપીસ | not run | odd: "two point three five lakh" (1 clip) | not checked |
| hi | `42, गुलमोहर कुंज` (house number) | चार दो | not run | read digit by digit (1 clip) | not checked |

The rows above are from the probe and the pilot: small samples, Saaras alone, graded by hand.

#### The same faults counted on the benchmark (`bulbul:v4-flash`, exploratory)

The 120 lines and the rule used for `bulbul:v3` just below, in a separate experiment. The two columns were not tested against
each other.

| Fault, text as typed | v4-flash | v4-flash, rewritten | `bulbul:v3`, same lines | Earlier, smaller sample on v4-flash |
| --- | --- | --- | --- | --- |
| Paise as a decimal, by word or figure | 16 of 16 | 0 of 16 | 16 of 16 | 4 of 4 (probe) |
| The same, by the decimal word alone | 14 of 16, 2 unclear | 0 of 16 | 13 of 16, 3 unclear | |
| Clock word doubled, times not on the hour | 12 of 23, 1 unclear (hi 0 of 8, mr 5 of 7, gu 7 of 8) | 0 of 23, 2 unclear | 19 of 23, 1 unclear | 2 of 3 (probe) |
| "Point" before lakh or crore | 7 of 7 | 0 of 7, 1 unclear | 7 of 7 | not run |
| English "rupees" | 16 of 36, 4 unclear (hi 0 of 14, mr 8 of 12, gu 8 of 10) | 0 of 36 | 18 of 36, 2 unclear | 4 of 4 (mr, gu, probe) |
| Slash date with the month not named | 2 of 19 (1 after reading: gu, `ના` attached) | 0 of 19 | 2 of 19 (1 after reading) | 1 of 1 (gu, `ના` attached) |
| English digits in codes with letters (hi, mr, gu) | 2 of 19, 16 unclear | 0 of 19, 12 unclear | 1 of 19, 16 unclear | 6 of 6 (probe) |
| The same, IndicConformer alone | 15 of 19 | 0 of 19 | 17 of 19 | |

- **The score hides these too.** On the phone line it counted as heard 13 of the 16 paise amounts, all 12 doubled clock
  words, all 7 "point" amounts and 14 of the 16 "rupees".
- The adaptive version kept 1 paise and 1 "rupees" fault, both in gu-b05, an as-typed clip that it handed back.
- **Looked for and found 0 times** by two of three: half of the day lost (0 of 33, not testable for AM and PM, as below);
  English digits in codes of digits only (0 of 10, 4 unclear) and in phone numbers (0 of 24, 8 unclear); slash date read
  month first (0 of 19, 2 unclear); month before the day in English (0 of 6); phone read as numbers (0 of 32, 16 unclear); a
  code read as a quantity (digits only 0 of 13, 7 unclear; with letters 0 of 25, 21 unclear); house number digit by digit (0
  of 6, 2 unclear); dollars (0 of 46); Hindi clock word in Marathi (0 of 8).

#### The same faults counted on the benchmark (`bulbul:v3`, exploratory)

120 call lines, clean audio. A fault counts when at least two of three recognisers show it in their transcripts (Whisper,
IndicConformer and Gemini; Voxtral in place of IndicConformer in English). The list of patterns was written before the
count. No claim rests on it, and it was made from transcripts only. "Unclear" means fewer than two recognisers could show it
either way, often because they write figures. It does not mean right.

| Fault, text as typed | hi | mr | gu | en | All | Rewritten | Earlier, smaller sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Paise as a decimal, by word or figure | 4 of 4 | 4 of 4 | 5 of 5 | 3 of 3 | 16 of 16 | 0 of 16 | 7 of 7 (pilot lines) |
| The same, by the decimal word alone | | | | | 13 of 16, 3 unclear | 0 of 16 | |
| Clock word doubled, times not on the hour | 5 of 8 | 7 of 7 | 7 of 8 | not counted | 19 of 23, 1 unclear | 0 of 23 | 10 of 11 (pilot lines) |
| "Point" before lakh or crore | 2 of 2 | 1 of 1 | 2 of 2 | 2 of 2 | 7 of 7 | 0 of 7 | 1 of 1 (gu) |
| English "rupees" | 0 of 14 | 9 of 12 | 9 of 10 | not counted | 18 of 36, 2 unclear | 0 of 36, 3 unclear | 4 of 4 (mr, gu, probe) |
| Slash date with the month not named | 0 of 5 | 0 of 4 | 2 of 4 | 0 of 6 | 2 of 19 | 0 of 19 | 1 of 1 (gu, `ના` attached) |
| Code of digits only read as a quantity | 1 of 4 | 0 of 3 | 0 of 3 | 0 of 3 | 1 of 13, 5 unclear | 0 of 13, 5 unclear | |
| Two-digit house number digit by digit | 1 of 1 | 0 of 2 | 0 of 2 | 0 of 1 | 1 of 6, 3 unclear | 0 of 6, 4 unclear | 1 of 1 (hi) |

- **Dates: 1, not 2, after reading.** `09/10/2027ના` had no month in all three transcripts. In the other line the month was
  said, by IndicConformer's transcript, and misspelt by the other two.
- **Code digits in English** (codes with letters; hi, mr, gu): only 1 of 19 by two of three, 16 unclear, because Whisper
  and Gemini write codes in figures. IndicConformer alone shows it in 17 of 19 as typed and 0 of 19 rewritten. The probe had
  6 of 6 by Saaras alone.
- **The score hides these.** It still counted as heard 12 of the 16 paise amounts, all 19 doubled clock words, 14 of the 18
  amounts with "rupees" and 6 of the 7 "point" amounts (clean audio).
- **The adaptive version kept a few:** 1 doubled clock word, 2 "point" amounts and 1 "rupees". Each is an as-typed clip
  that it handed back.

**Looked for and found 0 times** by two of three recognisers, text as typed:

- English digits in a code of digits only: 0 of 10, 2 unclear (hi, mr, gu).
- English digits in a phone number: 0 of 24, 6 unclear (hi, mr, gu).
- A slash date read month first: 0 of 19, 2 unclear. An English date with the month before the day: 0 of 6.
- A phone number read as numbers: 0 of 32, 13 unclear. Part of a code with letters read as a quantity: 0 of 25, 17 unclear.
- Rupees turned into dollars: 0 of 46. A Hindi clock word in a Marathi line: 0 of 8.
- Half of the day lost: 0 of 33. **This does not answer the AM and PM finding.** Every Hindi, Marathi and Gujarati benchmark
  line prints the part of the day in words, so the loss could not be tested there. The probe's 6 of 6 stands on its own sample.

### ElevenLabs `eleven_v3`

24 one-value readings: 7 correct, 8 odd, 9 wrong. Most rows below are from pilot call lines. All rewrites were read correctly.

| Lang | Sent | Heard | Fault | As words |
| --- | --- | --- | --- | --- |
| hi, mr, gu, en | `09/01/2027` | नौ जोव दो हज़ार ट्वेंटी सैंतीस; "nine zero one twenty twenty seven" | date wrong in all four | Hindi only: `नौ जनवरी दो हज़ार सत्ताईस` |
| en | `06/02/2027`, `06/07/2027`, `09/10/2027` | "six two twenty twenty seven" | month never named, 3 of 3 | `sixth February twenty twenty seven` |
| hi | `₹12,450` | पच्चा (probe); पच्चापचास (pilot) | stumble on "fifty" | `बारह हज़ार चार सौ पचास रुपये` |
| hi | `₹8,975.50` | ...रुपये पचास सौन | paise garbled | `...पचास पैसे` |
| hi | OTP `770177`; `4554` | सेवन सेवन ज़ीरो...; फोर पाँच फाइव फोर | English digits inside Hindi | `सात सात शून्य, एक सात सात`; `चार पाँच, पाँच चार` |
| hi | `90900 12345` | नौबाई नौ सौ नौ ज़ीरो एक दो थ्री फोर पाल्स | garbled | `नौ शून्य नौ शून्य शून्य, एक दो तीन चार पाँच` |
| gu | `KB47D9` | કેબી ફોર સેવન સેવન ડી નાઇન | a 7 too many, English digits (probe) | not checked in this sentence |
| mr | `₹12,450` | बारा हजार चालो रुपी अंजारा | 450 lost (probe) | not checked in this sentence |
| mr | `03/08/2027` | तीन बा आठ दोन हजार सत्तावीस | month not named | `तीन ऑगस्ट दोन हजार सत्तावीस` |
| mr | `₹2,344.75` | दोन हजार त्रिसो चौवन्नालीस रूपी सात पैसे | wrong amount | `दोन हजार तीनशे चव्वेचाळीस रुपये पंच्याहत्तर पैसे` |
| mr | `91122 33004` | नई अक एक व बी द्वा तीन स मील जे चार | unintelligible | `नऊ एक एक दोन दोन, तीन तीन शून्य शून्य चार` |
| mr | `1800 220 115` | अठराशे दोनशे वीस एकशे पंधरा | read as three numbers | `एक आठ शून्य शून्य, दोन दोन शून्य, एक एक पाच` |
| mr | `909909` | नऊ झिरो नऊ झिरो नऊ झिरो नऊ | seven digits for six | `नऊ शून्य नऊ, नऊ शून्य नऊ` |
| mr | `रात्री 9:05` | नऊ बज पाच | Hindi "baj" in Marathi | `नऊ वाजून पाच मिनिटे` (the rewrite dropped `वाजता`) |
| gu | `₹2.35 લાખ` | બે ડોલર પંચસે પંચી લાખ | rupees became dollars; amount wrong | `બે લાખ પાંત્રીસ હજાર રૂપિયા` |
| gu | `₹18,205` | અઢાર હજાર બે સો ત્રીસ | wrong amount | `અઢાર હજાર બસો પાંચ રૂપિયા` |
| gu | `09/10/2027ના` | નવ બે દસ બે હજાર સત્તાવીસ | date garbled | `નવ ઑક્ટોબર બે હજાર સત્તાવીસ` |
| gu | `1800 106 070` | અઢારસો એકસો છ ઝીરો સિત્તોર | read as numbers | `એક આઠ શૂન્ય શૂન્ય, એક શૂન્ય છ, શૂન્ય સાત શૂન્ય` |
| gu | code `3663` | ત્રણ હજાર છ સો ત્રેસઠ | read as a quantity | `ત્રણ છ, છ ત્રણ` |
| gu | `GB-70T-5115` | જી બી ડેશ સત્તર ટી ડેશ પંજાળ એક બંધ પંદર | garbled | `G B સાત, શૂન્ય T પાંચ, એક એક પાંચ` |
| gu | `7:45`, `8:55` | સાત મણિત પંતો ચાલીસ; પંચા પન | time garbled | `સાત વાગીને પિસ્તાલીસ મિનિટે` |
| gu | `₹1,013.30` | રૂપિયા ત્રીસ અણ | paise garbled | `ત્રીસ પૈસા` |
| en | booking `EN66F2020` | "...F twenty twenty" | code digits read as a year | `E N six, six F two, zero two zero` |

#### Counted on the benchmark (`eleven_v3`, older model, exploratory)

40 call lines, clean audio, same rule. "Unclear" here often means that the value was garbled, so the counts are lower bounds.

| Fault, text as typed | Values with it | Rewritten |
| --- | --- | --- |
| Slash date, month not named | 6 of 6 | 0 of 6 |
| "Point" before lakh or crore | 3 of 6 | 0 of 6 |
| Paise as a decimal | 3 of 11, 8 unclear | 0 of 11 |
| Phone number read as numbers | 3 of 10, 7 unclear | 0 of 10, 7 unclear |
| English "rupees" (hi, mr, gu) | 2 of 22, 9 unclear | 0 of 22, 1 unclear |
| Clock word doubled | 1 of 3 | 0 of 3 |
| Code of digits only read as a quantity | 1 of 9, 7 unclear | 0 of 9, 5 unclear |

The list has no pattern for "cents" said for paise, which four amounts show. Dollars were not found by two recognisers (0 of
29, 10 unclear), though the pilot has one such line above.

These transcripts are the most garbled of any model, so some of it may be the recogniser's trouble with unclear audio.
`apply_text_normalization` was not tried on `eleven_v3`.

## 5. What worked well

- **Sarvam `pace`** did what it said at 0.7 and 1.3 in all four languages, on plain and digit-heavy text (16 clips per value and
  model).
- **Sarvam phone numbers and OTPs** were read digit by digit in the sentence's language in every reading (16 of 16 per model).
  Dates in short sentences were day first and correct in 8 of 8 on v3 and 14 of 15 on v4-flash.
- **`eleven_v4` in Hindi, Marathi and Gujarati** read 48 of 51 values correctly, paise and codes included. On the benchmark
  it was heard right in 275 of 294 values as typed over all four languages.
- **ElevenLabs character times** came with 193 of 193 answers, with a time for each digit.
- **`bulbul:v4-flash` is quick and cheap**: median 383 ms, ₹2 per 1,000 characters. Its line-break pause was steady.
- **Sarvam `saaras:v4` verbatim** speech-to-text keeps numbers as they were spoken. It made section 4 possible.
- **`pitch` and `loudness`** on Sarvam moved the right way on both models (4 sentences each, thin).
- **Errors were mostly clear.** ElevenLabs' refusal of `previous_text` names the model and the parameter.

## 6. What the API should let a caller set

These are our requests, from the rules in `docs/natural-speech.md`. No setting tested
here does any of them for one value. The evidence is what sections 3 and 4 already hold. It shows the faults, not that a
setting would help a listener.

| Ask, per request | Evidence here |
| --- | --- |
| **Date order**: day first, month first or year first | `eleven_v4` read English slash dates month first, 6 of 6. `language_code: "en-IN"` is refused with HTTP 400. `apply_text_normalization: "on"` changed 0 of 10 misread items, 6 of them dates. Sarvam read no slash date month first (0 of 19, 2 unclear, on each model), but we found no setting that fixes the order. |
| **Normalisation set per kind of value** (money, date, time, phone, code) | See the next table. Each vendor has one switch for everything, and it fixed nothing measured (3.1). |
| **A value said twice, or slowly**, for a caller who is writing it down | No model called can slow one value (3.3). Whether saying a value twice helps was not tested on its own. |
| **Quarter-past, half-past and quarter-to wording** of times | Preference only. Nothing was measured. |

What "per kind" should cover, with the counts of section 4 for text as typed:

| Kind | What the caller wants | Sarvam `bulbul:v4-flash` / `bulbul:v3` | ElevenLabs `eleven_v4` |
| --- | --- | --- | --- |
| Money | paise as a number, never as a decimal | decimal in 16 of 16 / 16 of 16 | decimal in 0 of 16 |
| Money | lakh and crore amounts without "point" | "point" in 7 of 7 / 7 of 7 | "point" in 6 of 7 |
| Time | the half of the day kept | AM or PM lost in 6 of 6 / 6 of 6 (hi, mr, gu; probe) | lost in 0 of 6 (hi, mr, gu; probe) |
| Time | the clock word said once | doubled in 12 of 23 / 19 of 23 | doubled in 19 of 23 |
| Code | one character at a time, in the sentence's language | English digits in 6 of 6 / 6 of 6 (hi, mr, gu; probe) | English digits in 0 of 6 (hi, mr, gu; probe) |
| Phone | one digit at a time | read as numbers in 0 of 32, 16 unclear / 0 of 32, 13 unclear | 0 of 32, 22 unclear |

## 7. Not tested

- What people hear. A listening pilot by one person helped find where to look; it is not counted in any result.
- Whether a caller can write a value down.
- Other voices, including Indian voices on ElevenLabs, and cloned voices. More than one take of a reading.
- Loss of AM and PM on either Sarvam model in call lines: the benchmark's Hindi, Marathi and Gujarati lines print the part
  of the day.
- `apply_text_normalization` on `eleven_v3`.
- Streaming and WebSocket endpoints.
- Pronunciation dictionaries, audio tags, emphasis, `!`.
- Names and addresses, beyond what appears inside the pilot and benchmark lines.
- Real telephony. The phone line and babble were simulated.
- Whether `previous_text` on `eleven_v4` improves a join.
- Azure, Cartesia, Murf, Polly.

**Sources.** `data/probe/` (`findings.md`, `capabilities.json`, `probe.csv`, `readings.csv`, `readings_more.csv`,
`preprocessing.csv`), `out/bench/test-sarvam/report/report.md`, `out/bench/test-eleven-v4/report/report.md`,
`out/bench/test-eleven-v3/report/report.md`, `out/bench/test-sarvam-v4flash/report/report.md`, `data/norms/`,
`docs/vendors/`, `docs/judges.md`. The pilot's scores, the pattern counts, the recounts and the fidelity check are in
files that are not in this repository.
