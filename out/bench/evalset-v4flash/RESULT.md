# Sarvam `bulbul:v4-flash`: natural speech against as written

Judged 29 December 2026. 672 lines, 1,600 values, each spoken in two versions, over a simulated phone line.

**Natural speech is better.** As written, 14.6 % of the values with digits did not get through. In natural speech, 7.8 % did not.
The difference is -6.8 points, with a 95 % interval from -9.2 to -4.5.
About half of the gain comes from times: this voice drops AM and PM, and reads 19:20 as "seven twenty". Natural speech
says the part of the day. The price is length: a line takes 1.41 times as long.

## Headline

Value error rate: values not heard, divided by values sent. Phone line. A value is heard if two of three recognisers write
it, strict matching (a time needs its half of the day, a date its month).

| | n | As written | Natural speech | Difference, points |
| --- | --- | --- | --- | --- |
| **Six kinds with digits** | 1,200 | **14.6 %** (175) [12.7, 16.7] | **7.8 %** (94) [6.4, 9.5] | **-6.8 [-9.2, -4.5]** |
| Names and addresses, apart | 400 | 23.0 % (92) | 24.8 % (99) | +1.8 [-2.4, +6.0], within noise |

- Measured. The interval of the difference resamples 234 whole sentences. Only the first row has a verdict.
- 141 values were heard only in natural speech, 60 only as written.
- No recogniser at all wrote the value in 100 cases as written and in 9 in natural speech (exploratory).

## The splits worth reading

For direction, not verdicts. An interval that includes zero means "within noise".

**By kind** (200 values each)

| Kind | As written | Natural speech | Difference, points |
| --- | --- | --- | --- |
| Time | 29.5 % | 8.0 % | -21.5 [-28.8, -14.3] |
| Date | 17.0 % | 7.5 % | -9.5 [-14.9, -4.2] |
| Phone | 12.5 % | 5.5 % | -7.0 [-12.0, -1.5] |
| Code | 12.5 % | 7.5 % | -5.0 [-10.2, +0.0], within noise |
| Quantity | 7.0 % | 7.0 % | 0.0 [-4.9, +4.6], within noise |
| Amount | 9.0 % | 11.5 % | +2.5 [-2.8, +7.5], within noise |

**By language** (300 values each). Do not rank languages: their sentences and judges differ.

| Language | As written | Natural speech | Difference, points |
| --- | --- | --- | --- |
| Hindi | 11.7 % | 4.3 % | -7.3 [-11.0, -3.9] |
| Marathi | 15.0 % | 8.3 % | -6.7 [-12.6, -1.0] |
| Gujarati | 26.3 % | 16.7 % | -9.7 [-15.9, -3.7] |
| Indian English | 5.3 % | 2.0 % | -3.3 [-6.2, -0.7] |

**By written format**, where the gain sits. Samples are small.

| Format | n | Missed as written | Missed in natural speech |
| --- | --- | --- | --- |
| Time with AM or PM (`8:45 PM`) | 25 | 22 | 3 |
| 24-hour time (`19:20`) | 31 | 29 | 4 |
| Time with the part of the day already written | 93 | 5 | 8 |
| Date with dashes (`19-04-2027`) | 22 | 7 | 0 |
| Date with slashes (`06/07/2027`) | 57 | 12 | 8 |
| First day of a range (`7-11 September`) | 14 | 8 | 3 |
| Plain and round amounts | 100 | 6 | 10 |

**By speed.** At 1.0 (618 values) 13.6 % fell to 6.1 %, and at 1.3 (291) 17.9 % fell to 6.5 %. At 0.7 (291) there was no
gain: 13.4 % and 12.7 %. Part of that is the judge: see "How far to trust it".

**By voice.** All four voices improved, by 6.0 to 8.0 points, and each interval leaves out zero.

## What goes wrong

All eight kinds, 1,600 values a version. A fault counts when two judges show it. Each missed value has one fault.

| Fault | As written | Natural speech |
| --- | --- | --- |
| AM, PM or part of day lost (200 times) | 38 | 0 |
| Value absent | 39 | 11 |
| Digit dropped, added or changed (400 phones and codes) | 30 | 7 |
| Digits wrong, judges differ on how | 11 | 7 |
| Wrong magnitude (400 amounts and quantities) | 4 | 2 |
| Day or year missing (200 dates) | 0 | 1 |
| Another value or other words | 123 | 128 |
| Judges do not agree on a fault | 22 | 37 |
| **All missed values** | **267** | **193** |

- "Another value or other words" is mostly names and addresses: 89 of 123, and 94 of 128.
- "Value absent" as written: 19 of the 39 are Gujarati dates. `06/07/2027` is said "six by seven by 2027", so no month is
  named. Nine are English times: `11.50 am` said as "eleven point five a.m." (3 of 6 such times), and 6 that the scorer
  refused unfairly (see "How far to trust it").
- Characters wrong in phone numbers (middle judge of three): 1.7 % as written, 0.9 % natural. In codes: 2.6 % and 2.4 %.

## Friction: heard, but at a cost

| Measure | As written | Natural speech | n |
| --- | --- | --- | --- |
| Length of a line, mean | 8.5 s | 12.7 s (1.41 times, median) | 672 lines |
| Words a line, mean | 13.7 | 28.3 | 672 lines |
| "Point" in rupees | 34 (10 more by one judge) of 45 | 1 of 49 | decimal amounts heard |
| Clock word said twice ("... मिनट बजे") | 47 of 72 | 0 of 108 | times not on the hour heard, hi, mr, gu |
| English "rupees" | 44 (1 more by one judge) of 132 | 0 of 127 | amounts heard, hi, mr, gu |
| Heard by two judges, not three | 32.0 % | 34.8 % | 1,333 and 1,407 values |

- 400 phone numbers and codes were said twice. The two sayings agreed in 349, differed in 11, and 40 are not settled.

## Clean and bad phone

Only the two free recognisers heard these, each on its own, so these rates cannot be compared with the headline. Bad phone
is street noise at 5 dB with 3 % of packets lost. Six kinds with digits.

| Line | Recogniser | n | As written | Natural speech | Difference, points |
| --- | --- | --- | --- | --- | --- |
| Clean | IndicConformer (hi, mr, gu) | 900 | 17.4 % | 5.0 % | -12.4 [-15.3, -9.6] |
| Phone | IndicConformer | 900 | 19.8 % | 12.8 % | -7.0 [-10.0, -4.1] |
| Bad phone | IndicConformer | 900 | 29.4 % | 25.9 % | -3.6 [-7.6, +0.4], within noise |
| Clean | Whisper | 1,200 | 26.9 % | 24.8 % | -2.1 [-5.2, +1.0], within noise |
| Phone | Whisper | 1,200 | 28.8 % | 28.3 % | -0.4 [-3.4, +2.6], within noise |
| Bad phone | Whisper | 1,200 | 46.2 % | 43.2 % | -3.0 [-6.1, +0.2], within noise |

- On bad phone both versions lose a lot: 12 to 21 points more than on the clean line. No gain is shown there.
- IndicConformer's losses in natural speech are partly its own fault. On bad phone, 69 of its 504 natural-speech transcripts
  are less than 0.7 times as long as the clean ones, against 10 of 504 as written.

## How far to trust it

- **Recognisers judged this, not people.** Their own mistakes are in every number.
- **Without the AM/PM and 24-hour times** the gain is smaller but still there: 124 to 87 of 1,144, -3.2 points [-5.5, -1.0]
  (exploratory).
- **Whisper alone shows no difference** (28.8 % and 28.3 %). It misspells Indian number words, and natural speech has more
  of them. Gemini, IndicConformer and Voxtral alone each show a gain (-9.1, -7.0 and -5.0 points).
- **The scorer is unfair to as written in one place.** English "nineteen fifty" is written "1950" by the judges and refused. With those 6
  values counted as heard, the gain is -6.2 [-8.7, -3.9] (exploratory).
- **IndicConformer drops part of long clips on the phone line.** Of its 79 natural-speech clips over 20 seconds, 28 phone
  transcripts are less than 0.7 times as long as the clean transcript of the same clip. As written, only 1 clip is that
  long. This counts against natural speech, mostly at speed 0.7.
- 85 of the 94 misses in natural speech were written by one judge, so many are thin votes and not lost values.
- Natural speech says phone numbers and codes twice. This run cannot tell whether the wording or the repeat helps there.
- The lines are invented, and nobody fluent has read them.

## Not run

- Speaking rate and pauses: Sarvam returns no word times.
- The noisy and quiet phone lines were recorded but not judged. The plan drops them.
- Read-back, and any listening by a person.

## Spend

| | This folder | With the ElevenLabs folder | Cap |
| --- | --- | --- | --- |
| OpenRouter | US$0.634 (Gemini 0.324, Voxtral 0.310) | US$0.799 | US$1.00 |
| Kaggle | 3.45 GPU-hours | 3.74 GPU-hours | 12 GPU-hours |

Measured, from our judge ledger and Kaggle's quota page. Judging made no Sarvam or ElevenLabs calls.
The speech cost INR 296.00 at list price before tax (measured from our ledger).

Full tables: `out/bench/evalset-v4flash-phone/report/measures.md`. Steps: `JUDGE_LOG.md`. Scoring: `score.sh`. Neither is in the repo.
Exploratory counts, made after seeing the result: `sens.py`, `half.py`, `trunc.py` (not in the repo).
