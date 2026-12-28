# Failures and friction: elevenlabs eleven_v4, run fa417dc566

168 lines of `data/evalset`. Judges: kaggle-judge:whisper, kaggle-judge:indic, gemini, voxtral. Matcher: strict. Made by `scripts/eval_measures.py` from stored files.

## Headline

Value error rate on the phone line, six kinds with digits, n = 299: as written 6.7% (20/299) [4.4, 10.1], natural speech 7.0% (21/299) [4.6, 10.5]. Difference +0.3 [-3.6, +4.1] points, over 140 sentences: within noise.

A version is better if the 95% interval of the difference leaves out zero. The interval resamples whole sentences, because the lines made from one tend to fail together. The intervals of single rates are Wilson's and take values as independent. Only the headline has a verdict; every other table is for direction.

Names and addresses, apart:

| Values | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| names and addresses | 101 | 12.9% (13/101) [7.7, 20.8] | 17.8% (18/101) [11.6, 26.4] | +5.0 [-2.2, +12.5] | 72 |

## Where the errors are

Phone line, six kinds with digits.

### By kind

| Kind | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| amount | 51 | 2.0% (1/51) [0.3, 10.3] | 11.8% (6/51) [5.5, 23.4] | +9.8 [+0.0, +20.4] | 44 |
| code | 49 | 8.2% (4/49) [3.2, 19.2] | 8.2% (4/49) [3.2, 19.2] | +0.0 [-9.8, +9.8] | 41 |
| date | 50 | 8.0% (4/50) [3.2, 18.8] | 2.0% (1/50) [0.4, 10.5] | -6.0 [-13.5, +0.0] | 40 |
| phone | 51 | 3.9% (2/51) [1.1, 13.2] | 2.0% (1/51) [0.3, 10.3] | -2.0 [-8.8, +4.1] | 47 |
| quantity | 50 | 6.0% (3/50) [2.1, 16.2] | 4.0% (2/50) [1.1, 13.5] | -2.0 [-9.4, +4.2] | 43 |
| time | 48 | 12.5% (6/48) [5.9, 24.7] | 14.6% (7/48) [7.2, 27.2] | +2.1 [-10.9, +14.3] | 38 |

### By language

| Language | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| en-IN | 75 | 6.7% (5/75) [2.9, 14.7] | 0.0% (0/75) [0.0, 4.9] | -6.7 [-12.8, -1.4] | 37 |
| gu-IN | 73 | 8.2% (6/73) [3.8, 16.8] | 15.1% (11/73) [8.6, 25.0] | +6.8 [-1.5, +16.1] | 35 |
| hi-IN | 75 | 2.7% (2/75) [0.7, 9.2] | 6.7% (5/75) [2.9, 14.7] | +4.0 [-2.8, +10.8] | 36 |
| mr-IN | 76 | 9.2% (7/76) [4.5, 17.8] | 6.6% (5/76) [2.8, 14.5] | -2.6 [-10.3, +5.1] | 32 |

### By kind and language

| Kind and language | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| amount en-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 0.0% (0/13) [0.0, 22.8] | +0.0 [+0.0, +0.0] | 12 |
| amount gu-IN | 12 | 0.0% (0/12) [0.0, 24.2] | 41.7% (5/12) [19.3, 68.0] | +41.7 [+15.4, +70.0] | 10 |
| amount hi-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 0.0% (0/13) [0.0, 22.8] | +0.0 [+0.0, +0.0] | 12 |
| amount mr-IN | 13 | 7.7% (1/13) [1.4, 33.3] | 7.7% (1/13) [1.4, 33.3] | +0.0 [-21.4, +23.1] | 10 |
| code en-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 0.0% (0/13) [0.0, 22.8] | +0.0 [+0.0, +0.0] | 12 |
| code gu-IN | 12 | 16.7% (2/12) [4.7, 44.8] | 0.0% (0/12) [0.0, 24.2] | -16.7 [-36.4, +0.0] | 10 |
| code hi-IN | 12 | 8.3% (1/12) [1.5, 35.4] | 8.3% (1/12) [1.5, 35.4] | +0.0 [-25.0, +25.0] | 10 |
| code mr-IN | 12 | 8.3% (1/12) [1.5, 35.4] | 25.0% (3/12) [8.9, 53.2] | +16.7 [+0.0, +45.5] | 9 |
| date en-IN | 12 | 25.0% (3/12) [8.9, 53.2] | 0.0% (0/12) [0.0, 24.2] | -25.0 [-50.0, +0.0] | 10 |
| date gu-IN | 12 | 8.3% (1/12) [1.5, 35.4] | 8.3% (1/12) [1.5, 35.4] | +0.0 [+0.0, +0.0] | 10 |
| date hi-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 0.0% (0/13) [0.0, 22.8] | +0.0 [+0.0, +0.0] | 11 |
| date mr-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 0.0% (0/13) [0.0, 22.8] | +0.0 [+0.0, +0.0] | 9 |
| phone en-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 0.0% (0/13) [0.0, 22.8] | +0.0 [+0.0, +0.0] | 12 |
| phone gu-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 7.7% (1/13) [1.4, 33.3] | +7.7 [+0.0, +25.0] | 12 |
| phone hi-IN | 12 | 0.0% (0/12) [0.0, 24.2] | 0.0% (0/12) [0.0, 24.2] | +0.0 [+0.0, +0.0] | 11 |
| phone mr-IN | 13 | 15.4% (2/13) [4.3, 42.2] | 0.0% (0/13) [0.0, 22.8] | -15.4 [-33.3, +0.0] | 12 |
| quantity en-IN | 12 | 0.0% (0/12) [0.0, 24.2] | 0.0% (0/12) [0.0, 24.2] | +0.0 [+0.0, +0.0] | 10 |
| quantity gu-IN | 12 | 8.3% (1/12) [1.5, 35.4] | 16.7% (2/12) [4.7, 44.8] | +8.3 [+0.0, +27.3] | 11 |
| quantity hi-IN | 13 | 0.0% (0/13) [0.0, 22.8] | 0.0% (0/13) [0.0, 22.8] | +0.0 [+0.0, +0.0] | 12 |
| quantity mr-IN | 13 | 15.4% (2/13) [4.3, 42.2] | 0.0% (0/13) [0.0, 22.8] | -15.4 [-40.0, +0.0] | 10 |
| time en-IN | 12 | 16.7% (2/12) [4.7, 44.8] | 0.0% (0/12) [0.0, 24.2] | -16.7 [-41.7, +0.0] | 11 |
| time gu-IN | 12 | 16.7% (2/12) [4.7, 44.8] | 16.7% (2/12) [4.7, 44.8] | +0.0 [-27.3, +21.4] | 9 |
| time hi-IN | 12 | 8.3% (1/12) [1.5, 35.4] | 33.3% (4/12) [13.8, 60.9] | +25.0 [-9.1, +58.3] | 10 |
| time mr-IN | 12 | 8.3% (1/12) [1.5, 35.4] | 8.3% (1/12) [1.5, 35.4] | +0.0 [+0.0, +0.0] | 8 |

### By written format

| Written format | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| amount lakh_digits | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| amount paise | 8 | 0.0% (0/8) [0.0, 32.4] | 25.0% (2/8) [7.1, 59.1] | +25.0 [+0.0, +62.5] | 8 |
| amount plain | 11 | 0.0% (0/11) [0.0, 25.9] | 9.1% (1/11) [1.6, 37.7] | +9.1 [+0.0, +27.3] | 11 |
| amount range_high | 4 | 0.0% (0/4) [0.0, 49.0] | 0.0% (0/4) [0.0, 49.0] | +0.0 [+0.0, +0.0] | 4 |
| amount range_low | 4 | 0.0% (0/4) [0.0, 49.0] | 25.0% (1/4) [4.6, 69.9] | +25.0 [+0.0, +75.0] | 4 |
| amount round | 15 | 0.0% (0/15) [0.0, 20.4] | 13.3% (2/15) [3.7, 37.9] | +13.3 [+0.0, +33.3] | 14 |
| amount scale_crore | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| amount scale_lakh | 6 | 16.7% (1/6) [3.0, 56.4] | 0.0% (0/6) [0.0, 39.0] | -16.7 [-50.0, +0.0] | 6 |
| code digits_3_3 | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| code digits_4 | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| code digits_6 | 10 | 0.0% (0/10) [0.0, 27.8] | 0.0% (0/10) [0.0, 27.8] | +0.0 [+0.0, +0.0] | 10 |
| code hyphens_2 | 5 | 20.0% (1/5) [3.6, 62.4] | 0.0% (0/5) [0.0, 43.4] | -20.0 [-60.0, +0.0] | 5 |
| code hyphens_4 | 6 | 16.7% (1/6) [3.0, 56.4] | 16.7% (1/6) [3.0, 56.4] | +0.0 [-50.0, +50.0] | 6 |
| code last_four | 6 | 0.0% (0/6) [0.0, 39.0] | 0.0% (0/6) [0.0, 39.0] | +0.0 [+0.0, +0.0] | 5 |
| code long_12 | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| code long_14 | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| code long_groups | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| code mixed_9 | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| code plate_solid | 2 | 50.0% (1/2) [9.5, 90.5] | 50.0% (1/2) [9.5, 90.5] | +0.0 [-100.0, +100.0] | 2 |
| code plate_spaces | 6 | 16.7% (1/6) [3.0, 56.4] | 33.3% (2/6) [9.7, 70.0] | +16.7 [+0.0, +60.0] | 5 |
| code prefix_digits | 5 | 0.0% (0/5) [0.0, 43.4] | 0.0% (0/5) [0.0, 43.4] | +0.0 [+0.0, +0.0] | 5 |
| date dash | 5 | 20.0% (1/5) [3.6, 62.4] | 0.0% (0/5) [0.0, 43.4] | -20.0 [-60.0, +0.0] | 5 |
| date day_month | 8 | 0.0% (0/8) [0.0, 32.4] | 0.0% (0/8) [0.0, 32.4] | +0.0 [+0.0, +0.0] | 8 |
| date day_month_year | 9 | 11.1% (1/9) [2.0, 43.5] | 11.1% (1/9) [2.0, 43.5] | +0.0 [+0.0, +0.0] | 9 |
| date month_first | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| date ordinal | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| date range_high | 4 | 25.0% (1/4) [4.6, 69.9] | 0.0% (0/4) [0.0, 49.0] | -25.0 [-100.0, +0.0] | 3 |
| date range_low | 4 | 0.0% (0/4) [0.0, 49.0] | 0.0% (0/4) [0.0, 49.0] | +0.0 [+0.0, +0.0] | 3 |
| date short_month | 4 | 0.0% (0/4) [0.0, 49.0] | 0.0% (0/4) [0.0, 49.0] | +0.0 [+0.0, +0.0] | 4 |
| date slash | 14 | 7.1% (1/14) [1.3, 31.5] | 0.0% (0/14) [0.0, 21.5] | -7.1 [-23.1, +0.0] | 13 |
| phone 3_3_4 | 4 | 0.0% (0/4) [0.0, 49.0] | 0.0% (0/4) [0.0, 49.0] | +0.0 [+0.0, +0.0] | 4 |
| phone 4_3_3 | 4 | 0.0% (0/4) [0.0, 49.0] | 25.0% (1/4) [4.6, 69.9] | +25.0 [+0.0, +75.0] | 4 |
| phone 5_5 | 19 | 5.3% (1/19) [0.9, 24.6] | 0.0% (0/19) [0.0, 16.8] | -5.3 [-15.8, +0.0] | 19 |
| phone hyphen | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| phone landline | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| phone plus_91 | 4 | 25.0% (1/4) [4.6, 69.9] | 0.0% (0/4) [0.0, 49.0] | -25.0 [-75.0, +0.0] | 4 |
| phone solid | 12 | 0.0% (0/12) [0.0, 24.2] | 0.0% (0/12) [0.0, 24.2] | +0.0 [+0.0, +0.0] | 11 |
| phone toll_free | 5 | 0.0% (0/5) [0.0, 43.4] | 0.0% (0/5) [0.0, 43.4] | +0.0 [+0.0, +0.0] | 5 |
| quantity decimal | 3 | 0.0% (0/3) [0.0, 56.1] | 0.0% (0/3) [0.0, 56.1] | +0.0 [+0.0, +0.0] | 3 |
| quantity half_quarter | 8 | 25.0% (2/8) [7.1, 59.1] | 0.0% (0/8) [0.0, 32.4] | -25.0 [-50.0, +0.0] | 8 |
| quantity range_high | 4 | 0.0% (0/4) [0.0, 49.0] | 0.0% (0/4) [0.0, 49.0] | +0.0 [+0.0, +0.0] | 4 |
| quantity range_low | 4 | 0.0% (0/4) [0.0, 49.0] | 0.0% (0/4) [0.0, 49.0] | +0.0 [+0.0, +0.0] | 4 |
| quantity scale | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| quantity whole | 28 | 3.6% (1/28) [0.6, 17.7] | 7.1% (2/28) [2.0, 22.6] | +3.6 [+0.0, +11.5] | 26 |
| quantity whole_comma | 1 | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | +0.0 [+0.0, +0.0] | 1 |
| time am_pm | 5 | 0.0% (0/5) [0.0, 43.4] | 20.0% (1/5) [3.6, 62.4] | +20.0 [+0.0, +60.0] | 5 |
| time am_pm_dot | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| time clock_24 | 6 | 33.3% (2/6) [9.7, 70.0] | 16.7% (1/6) [3.0, 56.4] | -16.7 [-66.7, +33.3] | 6 |
| time day_part | 23 | 13.0% (3/23) [4.5, 32.1] | 13.0% (3/23) [4.5, 32.1] | +0.0 [-17.4, +17.4] | 22 |
| time range_high | 3 | 0.0% (0/3) [0.0, 56.1] | 0.0% (0/3) [0.0, 56.1] | +0.0 [+0.0, +0.0] | 2 |
| time range_low | 3 | 33.3% (1/3) [6.1, 79.2] | 33.3% (1/3) [6.1, 79.2] | +0.0 [+0.0, +0.0] | 2 |
| time whole_hour | 6 | 0.0% (0/6) [0.0, 39.0] | 16.7% (1/6) [3.0, 56.4] | +16.7 [+0.0, +50.0] | 6 |

### By voice

Not available: one voice spoke every line of this run.

### By speed

Not available: no speed was set for the lines of this run.

## Each line condition

Six kinds with digits. A judge alone hears its own languages only.

| Line and judge | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| phone, panel | 299 | 6.7% (20/299) [4.4, 10.1] | 7.0% (21/299) [4.6, 10.5] | +0.3 [-3.6, +4.1] | 140 |
| phone, kaggle-judge:whisper alone | 299 | 16.7% (50/299) [12.9, 21.4] | 21.7% (65/299) [17.4, 26.8] | +5.0 [+0.3, +10.0] | 140 |
| phone, kaggle-judge:indic alone | 224 | 12.9% (29/224) [9.2, 18.0] | 14.7% (33/224) [10.7, 20.0] | +1.8 [-3.2, +6.7] | 103 |
| phone, gemini alone | 299 | 8.4% (25/299) [5.7, 12.1] | 7.0% (21/299) [4.6, 10.5] | -1.3 [-5.3, +2.4] | 140 |
| phone, voxtral alone | 75 | 9.3% (7/75) [4.6, 18.0] | 1.3% (1/75) [0.2, 7.2] | -8.0 [-14.7, -2.6] | 37 |

- clean: not available: not in the run, or no judge has scored it.
- phone, babble at 10 dB: not available: not in the run, or no judge has scored it.
- bad phone: not available: not in the run, or no judge has scored it.
- quiet phone: not available: not in the run, or no judge has scored it.

## Failures

### Characters wrong in phones and codes

Phone line. Characters dropped, added or changed, over characters sent; two swapped neighbours are two. A judge that wrote nothing like the value, or gave no answer, lost every character.

| Kind | Version | Values | Characters sent | Middle judge | Best judge | Each judge |
| --- | --- | --- | --- | --- | --- | --- |
| phone | as written | 51 | 513 | 0.4% | 0.0% | kaggle-judge:whisper 4.3% (22/513); kaggle-judge:indic 5.0% (19/382); gemini 0.8% (4/513); voxtral 1.5% (2/131) |
| phone | natural speech | 51 | 513 | 0.2% | 0.0% | kaggle-judge:whisper 7.8% (40/513); kaggle-judge:indic 0.0% (0/382); gemini 0.6% (3/513); voxtral 0.8% (1/131) |
| code | as written | 49 | 396 | 3.3% | 2.8% | kaggle-judge:whisper 9.1% (36/396); kaggle-judge:indic 32.5% (96/295); gemini 4.0% (16/396); voxtral 0.0% (0/101) |
| code | natural speech | 49 | 396 | 1.8% | 0.0% | kaggle-judge:whisper 8.6% (34/396); kaggle-judge:indic 32.2% (95/295); gemini 0.5% (2/396); voxtral 0.0% (0/101) |

### Fault types

Phone line, all eight kinds, read from the transcripts by rule. A fault counts when two judges show it, or when only one judge is able to (marked). What was lost ranks above how it was said: a value that is absent, then its size, its unit or currency, its month or half of the day, its digits, any other wrong value, and last a value read as one number or in another language. A value counts once, under the first of these.

| Fault | Values it can happen to | As written: missed values | Natural speech: missed values | As written: heard all the same | Natural speech: heard all the same |
| --- | --- | --- | --- | --- | --- |
| value absent | 400 | 6 | 0 | 0 | 0 |
| wrong magnitude | 101 | 0 | 1 | 0 | 0 |
| wrong unit or currency | 80 | 0 | 0 | 0 | 0 |
| unit or currency missing | 80 | 0 | 0 | 0 | 0 |
| day and month swapped | 50 | 2 | 0 | 0 | 0 |
| month not named | 50 | 0 | 0 | 0 | 0 |
| day or year missing | 50 | 0 | 0 | 0 | 0 |
| AM, PM or part of day lost | 48 | 0 | 0 | 0 | 0 |
| AM, PM or part of day wrong | 48 | 0 | 0 | 0 | 0 |
| digit dropped | 100 | 0 | 1 | 0 | 0 |
| digit added | 100 | 2 | 0 | 0 | 0 |
| digits swapped | 100 | 0 | 0 | 0 | 0 |
| digit changed | 100 | 0 | 0 | 0 | 0 |
| another value or other words | 400 | 17 | 22 | 0 | 0 |
| read as one number | 100 | 0 | 0 | 1 (1 of them by one judge) | 0 |
| digits in another language | 100 | 0 | 0 | 0 | 0 |
| digits wrong, judges differ on how |  | 0 | 0 |  |  |
| no audio was made |  | 0 | 0 |  |  |
| no answer from two judges |  | 0 | 0 |  |  |
| no fault that enough judges show |  | 6 | 15 |  |  |
| all missed values | 400 | 33 | 39 |  |  |

## Friction: the value was heard, at a cost

### Length

| Lines | N | Seconds, as written (mean) | Seconds, natural speech (mean) | Times as long (median) | Words, as written (mean) | Words, natural speech (mean) | Times the words (median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| every line | 168 | 9.1 | 13.3 | 1.47 | 13.6 | 28.0 | 2.17 |
| lines with every value heard in both versions | 117 | 9.0 | 13.4 | 1.53 | 13.4 | 28.8 | 2.33 |

### Speaking rate over the value

Values heard in both versions, from the word times stored with the clean clip.

| Measure | Values | As written (median) | Natural speech (median) |
| --- | --- | --- | --- |
| digits_s | 90 | 3.32 | 3.12 |
| pause before, ms | 166 | 0.00 | 367.50 |
| syllables_s | 250 | 6.25 | 5.46 |

### Thin agreement

Of the values the panel heard, the share that two judges wrote and the third did not.

| Version | Two of three [95%] |
| --- | --- |
| as written | 28.3% (104/367) [24.0, 33.2] |
| natural speech | 29.4% (106/361) [24.9, 34.3] |

### Loss from the clean line

Not available: the clean line is not in the run, or no judge has scored it.

### The two sayings of a repeated value

100 phone numbers and codes said twice (natural speech), phone line. Two judges must say the same.

|  | agree | differ | one saying not found | not settled |
| --- | --- | --- | --- | --- |
| value | 96 | 1 | 0 | 3 |
| kaggle-judge:whisper | 72 | 3 | 0 | 25 |
| kaggle-judge:indic | 57 | 2 | 4 | 11 |
| gemini | 97 | 2 | 0 | 1 |
| voxtral | 24 | 2 | 0 | 0 |

### Faults of form

Values the panel heard, phone line. Two judges must show it; where only one is able to, it is counted apart. Cells: fault / by one judge / clean / cannot tell.

| Fault | Counted over | As written | Natural speech |
| --- | --- | --- | --- |
| "point" in rupees | amounts written with a decimal | 4 / 2 / 7 / 1 (n = 14) | 0 / 0 / 13 / 0 (n = 13) |
| clock word said twice | times in hi, mr and gu that are not on the hour | 16 / 0 / 9 / 2 (n = 27) | 0 / 0 / 23 / 2 (n = 25) |
| English "rupees" | amounts in hi, mr and gu | 0 / 0 / 37 / 0 (n = 37) | 0 / 0 / 32 / 0 (n = 32) |

## Limits

- A judge is a recogniser. Its own mistakes are in every count here.
- Judges that write figures hide how a number was said: those are the "cannot tell" cells.
- Nothing here was heard by a person.
