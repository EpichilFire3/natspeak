# ElevenLabs `eleven_v4`: natural speech against as written

Judged 29 December 2026. This is the small side run: 42 lines a language, one voice, phone line only.

**No measurable difference.** As written, 6.7 % of the values with digits did not get through. In natural speech it was 7.0 %.
The difference is +0.3 points, with a 95 % interval from -3.6 to +4.1, so it is within noise.
This run could only have shown a change of about 8 points (estimate from the plan). It cannot rule out a smaller one.

## Headline

Value error rate: values not heard, divided by values sent. Phone line, six kinds with digits. A value is heard if two of
three recognisers write it, strict matching.

| | As written | Natural speech | Difference, points |
| --- | --- | --- | --- |
| Six kinds with digits, n = 299 | 6.7 % (20) [4.4, 10.1] | 7.0 % (21) [4.6, 10.5] | +0.3 [-3.6, +4.1] |
| Names and addresses, apart, n = 101 | 12.9 % (13) | 17.8 % (18) | +5.0 [-2.2, +12.5] |

- Measured. The interval of the difference resamples 140 sentences.
- In the first row, 15 values were heard only in natural speech and 16 only as written.
- By Whisper alone, natural speech did worse on this model: 16.7 % (50 of 299) not heard as written against 21.7 % (65 of 299), +5.0 points [+0.3, +10.0].

## What is worth reading

These are for direction. The samples are small.

| Split | n | As written | Natural speech | Difference, points |
| --- | --- | --- | --- | --- |
| Indian English | 75 | 5 missed | 0 missed | -6.7 [-12.8, -1.4] |
| Hindi | 75 | 2 | 5 | +4.0 [-2.8, +10.8] |
| Marathi | 76 | 7 | 5 | -2.6 [-10.3, +5.1] |
| Gujarati | 73 | 6 | 11 | +6.8 [-1.5, +16.1] |
| Gujarati amounts | 12 | 0 | 5 | +41.7 [+15.4, +70.0] |

- **English slash dates.** `eleven_v4` read two of them month first: 3 January 2024 was said as March 1. Natural speech names
  the month, and no English value was missed.
- **Gujarati amounts** got worse on 12 values. Two of the five are half words: ₹1,500 as "દોઢ હજાર" and ₹2,500 as "અઢી હજાર",
  which Gemini wrote as 15,000 and 18,000. IndicConformer wrote both correctly. So this may be the judge and not the voice.
- **Most misses in natural speech are thin.** For 18 of the 21, one judge did write the value. No judge wrote it for 3
  values, against 6 as written (exploratory, counted after seeing the result).

## Fault types

All eight kinds, 400 values a version. A fault counts when two judges show it.

| | As written | Natural speech |
| --- | --- | --- |
| Missed in all | 33 | 39 |
| Value absent | 6 | 0 |
| Day and month swapped | 2 of 50 dates | 0 |
| Digit added | 2 | 0 |
| Digit dropped | 0 | 1 |
| Wrong magnitude | 0 | 1 |
| Another value or other words (mostly names and addresses) | 17 | 22 |
| Judges do not agree on a fault | 6 | 15 |

The one "wrong magnitude" is a range: "3 to 4 lakh", said correctly by the transcripts, but the scorer did not take its
lower end as 3 lakh. That is a scoring fault, not a speech fault.

## Friction

| Measure | As written | Natural speech | n |
| --- | --- | --- | --- |
| Length of a line, mean | 9.1 s | 13.3 s (1.47 times, median) | 168 lines |
| Words a line, mean | 13.6 | 28.0 | 168 lines |
| Digits a second over the value, median | 3.32 | 3.12 | 90 values |
| Syllables a second over the value, median | 6.25 | 5.46 | 250 values |
| Pause before the value, median | 0 ms | 368 ms | 166 values |
| Heard by two judges, not three | 28.3 % | 29.4 % | 367 and 361 values |
| Clock word said twice ("... मिनट बजे") | 16 of 27 | 0 of 25 | times not on the hour, hi, mr, gu |
| "Point" in rupees | 4 of 14 (2 more by one judge) | 0 of 13 | decimal amounts |
| English "rupees" | 0 of 37 | 0 of 32 | hi, mr, gu |

- Rates and pauses come from the word times ElevenLabs returns, on values heard in both versions.
- 100 phone numbers and codes were said twice. The two sayings agreed in 96, differed in 1, and 3 are not settled.

## Not run

- Clean and bad phone lines, other voices and other speeds. The plan leaves them out for this vendor.
- No person has listened to these clips.

## Spend

- OpenRouter: US$0.165 (Voxtral 0.084, Gemini 0.081). Kaggle: 0.29 GPU-hours. Both measured.
- Speech: 14,462 credits on ElevenLabs' meter before one retried clip (measured by us).

Full tables: `out/bench/evalset-eleven-v4-phone/report/measures.md`.
Scored with `out/bench/evalset-v4flash/score.sh out/bench/evalset-eleven-v4` (the script is not in the repo).
Exploratory counts: `sens.py` and `half.py` in `out/bench/evalset-v4flash/` (not in the repo).
