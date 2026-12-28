# Evaluation set, middle size

Written by `scripts/build_evalset.py` (seed 20261228); do not edit by hand. 672 lines, 1600 values.
The plan it is for: `docs/eval-plan.md`. Freeze it before a run and change nothing after.

**Everything here is invented.** A phone number here could belong to someone: never dial or message one.

- Schema: `BenchItem` in `src/voice_ai/bench/data.py`, the same as `data/bench/`.
- Each block of 84 lines a language holds exactly 25 values of each kind.
- The first 84 lines of a file are the small size, so `--n 84` picks it.
- Tags on a line: its block, its carrier sentence, the written format of each value, a voice slot and a speed.

## Values by kind

| | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| amount | 50 | 50 | 50 | 50 |
| date | 50 | 50 | 50 | 50 |
| time | 50 | 50 | 50 | 50 |
| phone | 50 | 50 | 50 | 50 |
| code | 50 | 50 | 50 | 50 |
| quantity | 50 | 50 | 50 | 50 |
| name | 50 | 50 | 50 | 50 |
| address | 50 | 50 | 50 | 50 |
| all values | 400 | 400 | 400 | 400 |
| lines | 168 | 168 | 168 | 168 |
| dates that can be swapped | 13 | 11 | 15 | 11 |

## Values by written format

| Kind, format | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| amount crore_digits | 5 | 4 | 7 | 1 |
| amount hundreds | 6 | 6 | 4 | 6 |
| amount lakh_digits | 7 | 8 | 6 | 7 |
| amount no_comma | 1 | 2 | 0 | 0 |
| amount paise | 9 | 9 | 8 | 10 |
| amount range_high | 2 | 2 | 5 | 4 |
| amount range_low | 2 | 2 | 5 | 4 |
| amount rs | 1 | 1 | 0 | 1 |
| amount scale_crore | 3 | 1 | 2 | 0 |
| amount scale_lakh | 1 | 1 | 4 | 3 |
| amount slash_dash | 2 | 2 | 0 | 2 |
| amount thousands | 11 | 12 | 9 | 12 |
| date dash | 6 | 6 | 6 | 4 |
| date day_month | 10 | 9 | 10 | 6 |
| date day_month_year | 10 | 10 | 10 | 8 |
| date month_first | 0 | 0 | 0 | 5 |
| date ordinal | 0 | 0 | 0 | 4 |
| date range_high | 2 | 5 | 4 | 3 |
| date range_low | 2 | 5 | 4 | 3 |
| date short_month | 4 | 2 | 3 | 3 |
| date slash | 16 | 13 | 13 | 14 |
| time am_pm | 6 | 6 | 6 | 0 |
| time am_pm_dot | 0 | 0 | 0 | 8 |
| time clock_24 | 7 | 6 | 7 | 6 |
| time day_part | 24 | 21 | 19 | 22 |
| time range_high | 3 | 5 | 6 | 4 |
| time range_low | 3 | 5 | 6 | 4 |
| time whole_hour | 7 | 7 | 6 | 6 |
| phone 3_3_4 | 6 | 6 | 6 | 6 |
| phone 4_3_3 | 4 | 4 | 4 | 4 |
| phone 5_5 | 22 | 22 | 22 | 22 |
| phone plus_91 | 6 | 6 | 6 | 6 |
| phone solid | 12 | 12 | 12 | 12 |
| code digits_3_3 | 3 | 5 | 4 | 1 |
| code digits_4 | 5 | 0 | 3 | 7 |
| code digits_6 | 9 | 5 | 4 | 3 |
| code hyphens_2 | 6 | 8 | 8 | 6 |
| code hyphens_4 | 7 | 7 | 8 | 8 |
| code mixed_6 | 1 | 7 | 1 | 5 |
| code mixed_9 | 2 | 3 | 4 | 4 |
| code plate_hyphens | 2 | 1 | 2 | 2 |
| code plate_solid | 2 | 1 | 1 | 0 |
| code plate_spaces | 3 | 2 | 4 | 3 |
| code prefix_digits | 7 | 7 | 7 | 7 |
| code prefix_hyphen | 3 | 4 | 4 | 4 |
| quantity decimal | 8 | 3 | 7 | 6 |
| quantity half_quarter | 6 | 5 | 7 | 6 |
| quantity range_high | 2 | 2 | 2 | 3 |
| quantity range_low | 2 | 2 | 2 | 3 |
| quantity scale | 3 | 0 | 3 | 0 |
| quantity whole | 29 | 33 | 29 | 32 |
| quantity whole_comma | 0 | 5 | 0 | 0 |
| name two_words | 50 | 50 | 50 | 50 |
| address block | 10 | 10 | 10 | 10 |
| address floor | 10 | 10 | 10 | 10 |
| address house | 30 | 30 | 30 | 30 |

## Carrier sentences: different sentences (lines made from them)

| | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| `bench/templates.py`, read by nobody fluent | 25 (69) | 24 (58) | 19 (32) | 17 (40) |
| lines of `data/bench` | 23 (59) | 27 (78) | 26 (94) | 27 (96) |
| sentences heard on the listening pages | 8 (25) | 8 (16) | 8 (23) | 8 (16) |
| new, read by nobody fluent | 5 (15) | 5 (16) | 5 (19) | 5 (16) |
