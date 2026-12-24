# Live vendor probe: what the APIs give for critical information

24 December 2026 (ledger times are UTC, so the first run reads 23 December). All text is invented. One voice per model:
Sarvam's default (`shubh` on `bulbul:v3`, `shubh_enhi_ads` on `bulbul:v4-flash`), ElevenLabs `21m00Tcm4TlvDq8ikWAM`,
Gemini `Kore`.

| Run | What | Clips |
| --- | --- | --- |
| 1, 02:16 to 02:30 IST | speed, pauses, value readings, joins, repeats (sections 1, 2, 4 and part of 3) | `bulbul:v3` 244, `bulbul:v4-flash` 244, `eleven_v3` 113, `eleven_v4` 80, `gemini-3.8-flash-tts` 5 |
| 2, 03:29 to 03:32 | Sarvam with `enable_preprocessing` on (section 5) | `bulbul:v3` 67, `bulbul:v4-flash` 16 |
| 3, 11:44 to 11:51 | more value readings on the current models (section 3) | `eleven_v4` 72, `bulbul:v4-flash` 46, `gemini-3.8-flash-tts` 8 |

**Limits of this evidence.** Nobody has listened to any clip. Every reading is one take, transcribed by a recogniser
(Sarvam Saaras v4, `verbatim` mode) and graded by hand from the transcript, so a recogniser error can look like a speech
error. No native speaker has checked the grades. Cells are small; anything on fewer than five clips is marked **thin**.

**Gemini is barely measured.** Its free tier answers 3 speech requests a minute and 10 a day, by its own 429 messages. Run
1 stopped after 5 clips and run 3 after 8 of 71 planned readings. Do not generalise from 8.

**Files.** `capabilities.json` (one row per model and need), `probe.csv` (every clip and measure of run 1),
`readings.csv` and `readings_more.csv` (value transcripts and grades), `preprocessing.csv` (run 2), `ledger.jsonl` (spend
of run 1), `examples/*.wav`.

**Do not rebuild these files without care.** `python -m voice_ai.analysis.probe report` rebuilds `capabilities.json` from
the cache and drops the rows edited by hand since. `scripts/probe_readings_more.py csv` puts back that script's own
verdicts, which are older than the grading rule in section 3. The plan of run 1 is the `study:` section of
`config/probe_plan.yaml`.

## 1. Request-level pace

Achieved speed = speaking time at default / speaking time with the parameter (pauses of 150 ms or more removed).
Median over sentences. 1.00 means nothing happened.

| Model, parameter | Requested | All (n) | Plain | Digit-heavy | hi | mr | gu | en |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bulbul:v3 `pace` | 0.70 | 0.69 (16) | 0.69 | 0.72 | 0.75 | 0.71 | 0.69 | 0.68 |
| | 0.85 | 0.85 (16) | 0.84 | 0.87 | 0.94 | 0.87 | 0.83 | 0.84 |
| | 1.15 | 1.16 (16) | 1.15 | 1.23 | 1.24 | 1.16 | 1.07 | 1.19 |
| | 1.30 | 1.33 (16) | 1.36 | 1.31 | 1.36 | 1.34 | 1.20 | 1.36 |
| bulbul:v4-flash `pace` | 0.70 | 0.75 (16) | 0.74 | 0.75 | 0.82 | 0.75 | 0.71 | 0.74 |
| | 0.85 | 0.87 (16) | 0.90 | 0.85 | 0.92 | 0.86 | 0.84 | 0.89 |
| | 1.15 | 1.13 (16) | 1.13 | 1.13 | 1.23 | 1.13 | 1.10 | 1.04 |
| | 1.30 | 1.34 (16) | 1.34 | 1.33 | 1.29 | 1.39 | 1.27 | 1.33 |
| eleven_v3 `speed` | 0.70 | 0.98 (8) | 0.98 | 0.94 | 0.92 | 0.98 | 0.94 | 1.00 |
| | 0.85 | 0.99 (8) | 1.02 | 0.97 | 0.90 | 1.03 | 1.02 | 1.00 |
| | 1.15 | 1.02 (8) | 1.03 | 0.98 | 0.91 | 1.00 | 1.06 | 1.03 |
| | 1.20 | 1.00 (8) | 1.04 | 0.96 | 0.98 | 0.98 | 1.03 | 0.99 |
| eleven_v4 `speed` | 0.70 | 0.99 (8) | 0.99 | 0.99 | 0.97 | 0.99 | 0.99 | 1.02 |
| | 1.20 | 1.00 (8) | 1.00 | 0.98 | 0.97 | 0.99 | 1.01 | 1.00 |

Per-language columns are 4 clips on Sarvam and 2 on ElevenLabs (**thin**).

- Sarvam obeys `pace` on both models at 0.7 and 1.3, on plain and digit-heavy text, in all four languages. **Mild
  steps are less reliable** (4 clips per cell, **thin**): less than half of the change asked for came through on
  bulbul:v3 at 0.85 in Hindi (0.94) and 1.15 in Gujarati (1.07), and on v4-flash at 1.15 in Indian English (1.04).
  The `capabilities.json` evidence for these rows starts with "Partly". Single clips are noisy: the same request's
  duration varies by a median 15 to 19% (section 4), and single ratios ran from 0.64 to 1.67.
- ElevenLabs `speed` did nothing measurable on v4 (16 clips) or v3 (32 clips). Every answer was HTTP 200. The v3 verdict
  (`ignored`) comes from all four languages together (n=8), and is weaker than v4's: 14 of its 44 pace clips stop in
  mid-sound (section 4). Without them the medians are 0.99, 1.01, 1.03 and 1.02 (n=4), still no effect, but too few
  to rule one out. One Hindi digit sentence gave 0.80 to 0.92 at all four speeds, slower even when asked to go
  faster; its only default clip stops in mid-sound and is shorter (5.2 s) than every other take (5.4 to 6.6 s). The
  other Hindi sentence gave 0.98 to 1.04.
- Gemini has no numeric pace. `style: "speak slowly"` gave 0.58 and 0.59, `"speak fast"` gave 1.63 (3 clips, **thin**,
  no repeats). With "speak slowly" the whole clip grew 2.7 times (pauses grew too). Verdict left `untested`.

How a pace verdict is reached: a sentence's baseline is the median of its default takes; the verdict uses the sentences
of all languages together, with a margin from their spread and from repeated identical requests. `works` needs both
outermost values to move the right way by more than the margin; `ignored` needs no value to move beyond it and half of
the change asked for to be ruled out; anything else, including no repeats, is `untested`.

## 2. Punctuation as a pause lever

The same sentence with one mark at one fixed word boundary. Median silence there, in ms. Sarvam: 3 sentences per
language (**thin** per language, 12 per column overall). ElevenLabs: 1 sentence per language, 2 for hi-IN on v3
(**thin** per language; 4 or 5 per cell overall). Sarvam gives no timings, so Saaras word times locate the boundary
and the silence is measured on the signal. ElevenLabs uses its own character times.

| Mark | v3 bulbul | v4-flash | eleven_v3 | eleven_v4 |
| --- | --- | --- | --- | --- |
| nothing | 0 | 0 | 10 | 146 |
| comma | 301 | 226 | 394 | 424 |
| full stop / danda | 251 | 259 | 725 | 504 |
| ellipsis | 281 | 316 | 662 | 502 |
| dash | 264 | 229 | 427 | 494 |
| line break | 416 | **544** | 15 | 105 |
| two commas | 287 | 267 | 415 | 417 |
| clips per cell | 12 | 12 | 5 | 4 (**thin**) |

By language (hi / mr / gu / en):

| Mark | bulbul:v3 | bulbul:v4-flash | eleven_v3 | eleven_v4 |
| --- | --- | --- | --- | --- |
| nothing | 0 / 38 / 0 / 0 | 165 / 150 / 0 / 0 | 142 / 162 / 0 / 10 | 270 / 167 / 125 / 0 |
| comma | **0** / 320 / 322 / 400 | 312 / 227 / 225 / 225 | 325 / 592 / 277 / 394 | 490 / 415 / 432 / 257 |
| full stop / danda | 245 / 347 / 253 / 233 | 267 / 265 / 265 / 232 | 554 / 587 / 1050 / 994 | 497 / 650 / 510 / 460 |
| ellipsis | 210 / 595 / 482 / 287 | 380 / 317 / 230 / 315 | 495 / 772 / 802 / 662 | 522 / 597 / 435 / 482 |
| dash | 32 / 300 / 372 / 255 | 190 / 300 / 210 / 180 | 426 / 347 / 427 / 705 | 530 / 545 / 457 / 442 |
| line break | **0** / 670 / 650 / **0** | 552 / 545 / 525 / 542 | 190 / 245 / 0 / 15 | 277 / 20 / 190 / 0 |
| two commas | **0** / 372 / 287 / 338 | 257 / 270 / 265 / 272 | 422 / 400 / 245 / 570 | 542 / 462 / 257 / 372 |

What to use:

- **bulbul:v4-flash: a line break.** 520 to 597 ms on all 12 clips, the most even lever found. Comma, stop, dash
  give about a quarter second; ellipsis a little more.
- **bulbul:v3: the full stop or danda** where a pause must happen (125 to 435 ms, never zero). In Hindi, the median pause
  for a comma, two commas and a line break was 0 (3 sentences).
- **ElevenLabs: the full stop or ellipsis** on v3 (per-language medians 0.50 to 1.05 s; comma and dash are shorter,
  0.28 to 0.71 s). On v4, comma, stop, ellipsis and dash have medians of 0.42 to 0.50 s over all four languages
  (per language 0.26 to 0.65 s). A line break does little. Two commas are no longer than one.
- No model called offers a way to ask for a given length. Gemini's two pause tags have no stated length and were not
  measured (429).
- The range per model, over the six marks: 251 to 416 ms on bulbul:v3, 226 to 544 on v4-flash, 15 to 725 on eleven_v3,
  105 to 504 on eleven_v4. `capabilities.json` also counts "nothing" in its `lo`, so it shows 0 on both Sarvam models
  and 10 on eleven_v3.

## 3. How values are read by default

### The grading rule

One rule for every model, applied to every row of `readings.csv` and `readings_more.csv` on 24 December:

- **wrong**: a listener could not recover the value from what was said. Another number, a lost or added digit, a date read
  as bare numbers with no month when day and month could be swapped, or a lost AM or PM when nothing else tells
  morning from evening.
- **odd**: the value can be recovered, but not said as a native speaker would. Paise as "point seven five", digits or
  "rupees" in English inside a Hindi, Marathi or Gujarati sentence, a clock word said twice.
- **correct**: everything else. A spoken hyphen in a code, "O" for zero, and AM or PM said as letters count as correct.

"Unclear" is used once, for a rewrite whose transcript cannot settle it.

Applying one rule moved 8 rows, seven one-value readings and one whole call line:

| Model | Item | Heard | Was | Now |
| --- | --- | --- | --- | --- |
| gemini-3.8-flash-tts | `09/01/2027` in hi, mr, gu, en | "nine one 2027" | odd | wrong (4 rows) |
| bulbul:v4-flash | gu `09/10/2027ના` | "zero nine by ten by 2027" | odd | wrong |
| eleven_v3 | gu `KB47D9` | ફોર સેવન સેવન ડી નાઇન, a 7 too many | odd | wrong |
| eleven_v3 | hi `KB47D9` | फोर्टी सेवन डी नाइन, "forty seven" | wrong | odd |
| eleven_v4 | gu call line with `₹2.35 લાખ` | "two point three five lakh", a fault already counted against `bulbul:v3` | correct | odd |

One rewrite also moved, from correct to unclear (below). The totals for `eleven_v3` did not change: one row went each way.

### Twelve standard values in four languages

Short sentences with `₹12,450`, `09/01/2027`, `98765 43210`, `OTP 482913`, `6:30 PM`, `KB47D9`, and a second set:
`₹3,07,500`, `23/11/2027`, `70058 00614`, `006152`, `11:45 AM`, `MH12-PN-0086`. `eleven_v3` had the first set only.
Correct / odd / wrong; the number of clips per kind is in the heading.

| Kind | bulbul:v3 (8) | bulbul:v4-flash (8) | eleven_v3 (4, **thin**) | eleven_v4 (8) | gemini-3.8-flash-tts (4, **thin**) |
| --- | --- | --- | --- | --- | --- |
| amount | 4 / 4 / 0 | 4 / 4 / 0 | 1 / 1 / 2 | 7 / 1 / 0 | 4 / 0 / 0 |
| date | 8 / 0 / 0 | 8 / 0 / 0 | 0 / 0 / 4 | 6 / 1 / 1 | 0 / 0 / 4 |
| time | 2 / 0 / **6** | 2 / 0 / **6** | 1 / 3 / 0 | 8 / 0 / 0 | not reached |
| phone | 8 / 0 / 0 | 8 / 0 / 0 | 3 / 1 / 0 | 8 / 0 / 0 | not reached |
| otp | 8 / 0 / 0 | 8 / 0 / 0 | 1 / 1 / 2 | 8 / 0 / 0 | not reached |
| code | 2 / 6 / 0 | 2 / 6 / 0 | 1 / 2 / 1 | 8 / 0 / 0 | not reached |
| **total** | **32 / 10 / 6** of 48 | **32 / 10 / 6** of 48 | **7 / 8 / 9** of 24 | **45 / 2 / 1** of 48 | **4 / 0 / 4** of 8 |

### Harder values, current models only

Values that `bulbul:v3` or `eleven_v3` had misread in longer pilot lines, now in one-value sentences. One per language,
plus three more dates in Indian English (**thin** per kind).

| Kind | bulbul:v4-flash | eleven_v4 |
| --- | --- | --- |
| paise (4) | 0 / 4 / 0 | 4 / 0 / 0 |
| time with its own clock word: hi, mr, gu (3) | 1 / 2 / 0 | 0 / 3 / 0 |
| `4:05 PM` in en (1) | 1 / 0 / 0 | 1 / 0 / 0 |
| date, day and month under 13: hi, mr, gu (3) | 2 / 0 / 1 | 3 / 0 / 0 |
| the same, en (4) | 4 / 0 / 0 | 0 / 0 / 4 |
| toll-free number (4) | 4 / 0 / 0 | 4 / 0 / 0 |
| four-digit code (4) | 4 / 0 / 0 | 4 / 0 / 0 |
| **total** (23) | **16 / 6 / 1** | **16 / 3 / 4** |

**Both sets together, by language**

| | hi, mr, gu | en |
| --- | --- | --- |
| bulbul:v4-flash | 29 / 15 / 7 of 51 | 19 / 1 / 0 of 20 |
| eleven_v4 | 48 / 3 / 0 of 51 | 13 / 2 / 5 of 20 |

### What goes wrong

- **Sarvam drops AM and PM** in Hindi, Marathi and Gujarati: 12 of 12 times (6 per model) were read as hour and minute
  only. English kept it (4 of 4, and `4:05 PM` on v4-flash).
- **Sarvam reads the digits of codes in English** inside those languages: 12 of 12, 6 per model (`के बी फोर सेवन डी
  नाइन`). It reads OTPs and phone numbers in the sentence's language.
- **Sarvam says the English word "rupees"** for `₹` in Marathi and Gujarati, 8 of 8 on the standard set. In Hindi it says
  रुपये.
- **Sarvam reads paise as decimals**: 4 of 4 on v4-flash, and 7 of 7 on v3 in pilot lines (section 5).
- **Sarvam doubles the clock word** in `9:05 वाजता` and `7:45 વાગ્યે` on v4-flash (2 of 2; the one Hindi sentence was
  right). On v3, 10 of 11 in pilot lines.
- **eleven_v4 reads Indian English dates month first, 6 of 6.** `09/01/2027`, `06/02/2027`, `05/04/2027`, `09/10/2027` and
  `08/09/2027` became September first, June second, May fourth, September tenth and August ninth: another day, wrong.
  `23/11/2027` was "November twenty third": odd. In the other three languages it read dates day first, 9 of 9.
- **eleven_v4 read `₹3,07,500` in Indian English** as "three hundred seven thousand five hundred" (1 clip).
- **eleven_v4 doubles the clock word** in short sentences, 3 of 3 (शाम पाँच बजकर पचपन मिनट **बजे**). In a longer line the same
  `रात्री 9:05 वाजता` came out right.
- **eleven_v3 read `09/01/2027` wrongly in all four languages.** In 14 of its 18 Hindi, Marathi and Gujarati readings it
  switched to English digits or words, or garbled the value. Its transcripts are the most garbled, so some of this may be the
  recogniser's trouble with unclear audio.
- **Gemini did not name the month in any of 4 dates**: तारीख नौ एक दो हज़ार सत्ताईस. In English it was "O nine of one of
  twenty twenty seven", which another mode of the recogniser wrote as "09 of 1 of 2027".
- No model read a phone number as one large number in these short sentences.

### Five call lines that eleven_v3 had misread, sent to eleven_v4

4 correct, 1 odd. Of the twelve values in them, eleven were read correctly. The odd one is `₹2.35 લાખ`, "two point three
five lakh rupees"; `eleven_v3` had said dollars.

### Settings tried on eleven_v4

`apply_text_normalization: "on"` gave the same reading on 10 of 10 misread items. `language_code: "en-IN"` was refused:
HTTP 400, "Model 'eleven_v4' does not support language_code 'en-IN'" (1 request).

### The same values sent as words

Every misread one-value sentence was sent again with the value written as words (`voice_ai.text.spoken.say`; the text is in
the CSV). Read correctly: `eleven_v4` 10 of 10, `bulbul:v4-flash` 22 of 23. The other one is unclear: Gujarati `KB47D9`
ends in નવ છ ("nine six") where the sentence has નવ છે ("nine" and "is"), probably the recogniser. Characters rose from 198 to 418
and from 425 to 920. A rewritten time says the part of the day in place of AM or PM. In one Marathi amount रुपये was heard
as रुपया. No native speaker has checked the words.

**Not tested:** more than one take or voice per item; Gemini times, phone numbers, OTPs, codes and rewrites; Gemini
`text_normalization`; `bulbul:v3` on the short harder sentences.

## 4. Smaller checks

### Sarvam pitch and loudness (4 sentences per setting, one per language, **thin**)

| Setting | bulbul:v3 | bulbul:v4-flash |
| --- | --- | --- |
| `pitch` -0.4, F0 change | -1.8 semitones (-3.3 to -0.1) | -3.1 (-3.2 to -1.6) |
| `pitch` +0.4 | +3.8 (+1.8 to +7.1) | +1.4 (+0.9 to +3.4) |
| `loudness` 0.6, level change | -4.4 dB (-4.9 to -3.5) | -4.5 (-5.1 to -4.2) |
| `loudness` 1.8 | +3.2 dB (+1.9 to +4.3) | +3.9 (+3.0 to +4.6) |

Both move the right way on both models. The unit of `pitch` is not semitones and the step is not even.

### ElevenLabs context for a stitched span

- **eleven_v3 refuses `previous_text` and `next_text`:** HTTP 400 `unsupported_model`, "not yet supported", on 3 of 3.
- **eleven_v4 accepts them** (1 request, HTTP 200). Its effect on the join was not measured: the 6,000 character cap
  was reached.
- F0 jump from the end of the preceding piece to the start of a span requested on its own, v3: **+4.7, +9.7 and +7.7
  semitones** (hi, gu, en; 3 joins, **thin**). The preceding piece is an unfinished clause, and no unbroken reading
  was made to compare with, so this shows the size of the seam, not how much of it context would remove.

### Clips that stop in mid-sound (eleven_v3)

**37 of 113 eleven_v3 clips end at speaking level with no decay** (pace 14 of 44, punctuation 10 of 35, readings 9 of
24, stitching 4 of 6, seed 0 of 4). No clip from the other models does: 0 of 80 eleven_v4, 488 Sarvam, 5 Gemini. The
median last frame is 10 dB below the clip's loudest on the flagged clips and 68 dB below on eleven_v4. The 9 flagged
reading clips' transcripts still reach the last word, so this may be a missing fade-out rather than lost words; none
was listened to. `probe.csv` has the flag per clip (measure `cut_off`).

### Seed, and the spread between identical requests

| Model | Same audio twice? | Duration spread, median (max) | Pause total spread, median (max) | Sentences x takes |
| --- | --- | --- | --- | --- |
| bulbul:v3 | no: 0 of 6 repeated sentences; 0 of 2 at `temperature` 0.01 | 19% (30%) | 0 ms (305) | 6 x 3 |
| bulbul:v4-flash | no, same counts | 15% (25%) | 247 ms (420) | 6 x 3 |
| eleven_v3 | no, with or without `seed: 7` (0 of 2 seeded pairs) | 8% (9%) | 0 ms (0) | 2 x 3 (**thin**) |
| eleven_v4 | no (repeats without seed); seed not tested in this run | 2% (3%) | 0 ms (0) | 2 x 2 (**thin**) |

### Timings and latency

Latency is one whole request from this machine, short sentences, one at a time.

| Model | Timings in the answer | Latency median / 90th percentile / max, ms | Clips |
| --- | --- | --- | --- |
| bulbul:v3 | none (0 of 244) | 572 / 1074 / 1570 | 244 |
| bulbul:v4-flash | none (0 of 244) | 383 / 808 / 1090 | 244 |
| eleven_v3 | character times (113 of 113) | 1427 / 2397 / 2955 | 113 |
| eleven_v4 | character times (80 of 80) | 1695 / 2765 / 3429 | 80 |
| gemini-3.8-flash-tts | none (0 of 5) | 3206 / 4412 / 4412 | 5 (**thin**) |

## 5. Sarvam with `enable_preprocessing: true`

Same day, after the first run. Sarvam's guide says to set it for numbers, dates and currency. All 48 `bulbul:v3` value
readings and 16 of the 48 `bulbul:v4-flash` ones (both times, the first code, the first amount; four languages) were
synthesised again with only that field added, plus 19 pilot lines that had shown a misreading (`bulbul:v3`, `shubh`).
Same recogniser (Saaras v4 `verbatim`), same grading rule. "Off" is the earlier recording. One take each way.
Data: `preprocessing.csv`; script: `scripts/probe_preprocessing.py`.

**Readings right, off → on**, by the item's language. Both models together; the denominator is the items run both ways.

| Kind: what counts as right | hi | mr | gu | en |
| --- | --- | --- | --- | --- |
| Time: AM/PM said | 0 → 0 of 4 | 0 → 0 of 4 | 0 → 0 of 4 | 4 → 4 of 4 |
| Code: digits in the sentence's language | 0 → 0 of 3 | 0 → 0 of 3 | 0 → 0 of 3 (1 unclear on) | 3 → 2 of 3 (1 unclear on) |
| Amount: whole, with the currency word in the language | 3 → 3 of 3 | 0 → 0 of 3 | 0 → 0 of 3 | 3 → 3 of 3 |
| Date (`v3` only) | 2 → 2 of 2 | 2 → 2 of 2 | 2 → 2 of 2 | 2 → 2 of 2 |
| Phone (`v3` only) | 2 → 2 of 2 | 2 → 2 of 2 | 2 → 2 of 2 | 2 → 2 of 2 |
| OTP (`v3` only) | 2 → 2 of 2 | 2 → 2 of 2 | 2 → 2 of 2 | 2 → 2 of 2 |

| Pilot fault (`v3`) | Right off | Right on |
| --- | --- | --- |
| Paise said as paise (hi 3, mr 1, gu 1, en 2) | 0 of 7 | 0 of 7 |
| Clock word not doubled (hi 4, mr 4, gu 3) | 1 of 11 | 1 of 11 |
| `09/10/2027ના` read as a date | 0 of 1 | 0 of 1 |
| `₹2.35 લાખ` not read "two point three five" | 0 of 1 | 0 of 1 |
| House number `42` not read "four two" | 0 of 1 | 0 of 1 |

**The switch fixed nothing we measured.** The transcripts are the same in every respect judged, apart from two new
doubts, each one clip:

- `bulbul:v4-flash`, gu `KB47D9`: heard as "seven**ty** nine" and `KB479` in three recogniser modes. The D may be
  lost.
- `bulbul:v3`, en `MH12-PN-0086`: heard "PM" for "PN" in three modes. M and N sound alike.

One take cannot tie either to the switch. Duration: median on/off ratio 1.03 (`v3` readings), 1.00 (v4-flash), 0.99
(lines), with single clips from 0.58 to 1.36; identical requests already differ this much (section 4). Latency: median
617 against 600 ms (`v3`), 361 against 358 ms (v4-flash), measured hours apart. No difference we can see.

**Not tested:** paise, dates, phones and OTPs on v4-flash with it on; the second code and second amount on v4-flash;
`dict_id`; inputs other than these (for example large numbers without commas, or units). Nobody listened.

**The guide on pauses**, "Punctuation controls pauses", from
https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/best-practices.md, read 2026-12-24: comma "Short
pause"; line break "Pause between paragraphs".

`capabilities.json` records the switch under `pronunciation` as `ignored`.

## Spend

| What | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- |
| Sarvam speech | ₹37.74, 15,098 characters | ₹7.87, 2,706 characters | ₹2.71, 1,354 characters |
| Sarvam speech-to-text | ₹7.56 | ₹2.99 | ₹4.72 |
| ElevenLabs | 5,992 characters by our ledger (₹45.54 at list price); the account's own counter rose less | none | 1,941 characters |
| Gemini speech | free tier, 5 clips | none | free tier, 8 clips |
