# Failures and friction: sarvam bulbul:v4-flash, run 6372fca674

672 lines of `data/evalset`. Judges: kaggle-judge:whisper, kaggle-judge:indic, gemini, voxtral. Matcher: strict. Made by `scripts/eval_measures.py` from stored files.

## Headline

Value error rate on the phone line, six kinds with digits, n = 1200: as written 14.6% (175/1200) [12.7, 16.7], natural speech 7.8% (94/1200) [6.4, 9.5]. Difference -6.8 [-9.2, -4.5] points, over 234 sentences: natural speech is better.

A version is better if the 95% interval of the difference leaves out zero. The interval resamples whole sentences, because the lines made from one tend to fail together. The intervals of single rates are Wilson's and take values as independent. Only the headline has a verdict; every other table is for direction.

Names and addresses, apart:

| Values | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| names and addresses | 400 | 23.0% (92/400) [19.1, 27.4] | 24.8% (99/400) [20.8, 29.2] | +1.8 [-2.4, +6.0] | 119 |

## Where the errors are

Phone line, six kinds with digits.

### By kind

| Kind | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| amount | 200 | 9.0% (18/200) [5.8, 13.8] | 11.5% (23/200) [7.8, 16.7] | +2.5 [-2.8, +7.5] | 69 |
| code | 200 | 12.5% (25/200) [8.6, 17.8] | 7.5% (15/200) [4.6, 12.0] | -5.0 [-10.2, +0.0] | 70 |
| date | 200 | 17.0% (34/200) [12.4, 22.8] | 7.5% (15/200) [4.6, 12.0] | -9.5 [-14.9, -4.2] | 73 |
| phone | 200 | 12.5% (25/200) [8.6, 17.8] | 5.5% (11/200) [3.1, 9.6] | -7.0 [-12.0, -1.5] | 75 |
| quantity | 200 | 7.0% (14/200) [4.2, 11.4] | 7.0% (14/200) [4.2, 11.4] | +0.0 [-4.9, +4.6] | 71 |
| time | 200 | 29.5% (59/200) [23.6, 36.2] | 8.0% (16/200) [5.0, 12.6] | -21.5 [-28.8, -14.3] | 62 |

### By language

| Language | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| en-IN | 300 | 5.3% (16/300) [3.3, 8.5] | 2.0% (6/300) [0.9, 4.3] | -3.3 [-6.2, -0.7] | 55 |
| gu-IN | 300 | 26.3% (79/300) [21.7, 31.6] | 16.7% (50/300) [12.9, 21.3] | -9.7 [-15.9, -3.7] | 55 |
| hi-IN | 300 | 11.7% (35/300) [8.5, 15.8] | 4.3% (13/300) [2.5, 7.3] | -7.3 [-11.0, -3.9] | 71 |
| mr-IN | 300 | 15.0% (45/300) [11.4, 19.5] | 8.3% (25/300) [5.7, 12.0] | -6.7 [-12.6, -1.0] | 53 |

### By kind and language

| Kind and language | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| amount en-IN | 50 | 0.0% (0/50) [0.0, 7.1] | 0.0% (0/50) [0.0, 7.1] | +0.0 [+0.0, +0.0] | 17 |
| amount gu-IN | 50 | 24.0% (12/50) [14.3, 37.4] | 32.0% (16/50) [20.8, 45.8] | +8.0 [-9.5, +20.7] | 13 |
| amount hi-IN | 50 | 2.0% (1/50) [0.4, 10.5] | 2.0% (1/50) [0.4, 10.5] | +0.0 [-5.5, +6.4] | 24 |
| amount mr-IN | 50 | 10.0% (5/50) [4.3, 21.4] | 12.0% (6/50) [5.6, 23.8] | +2.0 [-10.9, +12.5] | 15 |
| code en-IN | 50 | 4.0% (2/50) [1.1, 13.5] | 2.0% (1/50) [0.4, 10.5] | -2.0 [-8.5, +4.3] | 16 |
| code gu-IN | 50 | 24.0% (12/50) [14.3, 37.4] | 8.0% (4/50) [3.2, 18.8] | -16.0 [-27.9, -5.3] | 16 |
| code hi-IN | 50 | 12.0% (6/50) [5.6, 23.8] | 8.0% (4/50) [3.2, 18.8] | -4.0 [-13.7, +5.9] | 22 |
| code mr-IN | 50 | 10.0% (5/50) [4.3, 21.4] | 12.0% (6/50) [5.6, 23.8] | +2.0 [-9.4, +13.6] | 16 |
| date en-IN | 50 | 4.0% (2/50) [1.1, 13.5] | 0.0% (0/50) [0.0, 7.1] | -4.0 [-10.3, +0.0] | 17 |
| date gu-IN | 50 | 46.0% (23/50) [33.0, 59.6] | 22.0% (11/50) [12.8, 35.2] | -24.0 [-39.3, -10.0] | 19 |
| date hi-IN | 50 | 8.0% (4/50) [3.2, 18.8] | 0.0% (0/50) [0.0, 7.1] | -8.0 [-15.4, -1.9] | 21 |
| date mr-IN | 50 | 10.0% (5/50) [4.3, 21.4] | 8.0% (4/50) [3.2, 18.8] | -2.0 [-10.9, +9.3] | 16 |
| phone en-IN | 50 | 6.0% (3/50) [2.1, 16.2] | 2.0% (1/50) [0.4, 10.5] | -4.0 [-11.8, +4.0] | 16 |
| phone gu-IN | 50 | 14.0% (7/50) [7.0, 26.2] | 8.0% (4/50) [3.2, 18.8] | -6.0 [-18.0, +6.8] | 17 |
| phone hi-IN | 50 | 16.0% (8/50) [8.3, 28.5] | 6.0% (3/50) [2.1, 16.2] | -10.0 [-22.2, +2.1] | 24 |
| phone mr-IN | 50 | 14.0% (7/50) [7.0, 26.2] | 6.0% (3/50) [2.1, 16.2] | -8.0 [-17.0, +0.0] | 18 |
| quantity en-IN | 50 | 0.0% (0/50) [0.0, 7.1] | 0.0% (0/50) [0.0, 7.1] | +0.0 [+0.0, +0.0] | 18 |
| quantity gu-IN | 50 | 16.0% (8/50) [8.3, 28.5] | 16.0% (8/50) [8.3, 28.5] | +0.0 [-12.7, +13.0] | 15 |
| quantity hi-IN | 50 | 2.0% (1/50) [0.4, 10.5] | 2.0% (1/50) [0.4, 10.5] | +0.0 [-5.4, +6.5] | 21 |
| quantity mr-IN | 50 | 10.0% (5/50) [4.3, 21.4] | 10.0% (5/50) [4.3, 21.4] | +0.0 [-12.5, +11.5] | 17 |
| time en-IN | 50 | 18.0% (9/50) [9.8, 30.8] | 8.0% (4/50) [3.2, 18.8] | -10.0 [-18.0, -3.6] | 15 |
| time gu-IN | 50 | 34.0% (17/50) [22.4, 47.8] | 14.0% (7/50) [7.0, 26.2] | -20.0 [-37.2, -2.1] | 14 |
| time hi-IN | 50 | 30.0% (15/50) [19.1, 43.8] | 8.0% (4/50) [3.2, 18.8] | -22.0 [-36.2, -9.3] | 20 |
| time mr-IN | 50 | 36.0% (18/50) [24.1, 49.9] | 2.0% (1/50) [0.4, 10.5] | -34.0 [-52.1, -17.6] | 13 |

### By written format

| Written format | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| amount crore_digits | 1 | 0.0% (0/1) [0.0, 79.3] | 100.0% (1/1) [20.7, 100.0] | +100.0 [+100.0, +100.0] | 1 |
| amount lakh_digits | 11 | 0.0% (0/11) [0.0, 25.9] | 0.0% (0/11) [0.0, 25.9] | +0.0 [+0.0, +0.0] | 6 |
| amount no_comma | 3 | 0.0% (0/3) [0.0, 56.1] | 0.0% (0/3) [0.0, 56.1] | +0.0 [+0.0, +0.0] | 3 |
| amount paise | 35 | 22.9% (8/35) [12.1, 39.0] | 14.3% (5/35) [6.3, 29.4] | -8.6 [-23.3, +5.7] | 24 |
| amount plain | 42 | 9.5% (4/42) [3.8, 22.1] | 9.5% (4/42) [3.8, 22.1] | +0.0 [-7.3, +6.8] | 32 |
| amount range_high | 10 | 0.0% (0/10) [0.0, 27.8] | 20.0% (2/10) [5.7, 51.0] | +20.0 [+0.0, +42.9] | 4 |
| amount range_low | 10 | 20.0% (2/10) [5.7, 51.0] | 30.0% (3/10) [10.8, 60.3] | +10.0 [+0.0, +21.4] | 4 |
| amount round | 58 | 3.4% (2/58) [1.0, 11.7] | 10.3% (6/58) [4.8, 20.8] | +6.9 [-3.6, +17.0] | 37 |
| amount rs | 5 | 0.0% (0/5) [0.0, 43.4] | 20.0% (1/5) [3.6, 62.4] | +20.0 [+0.0, +60.0] | 5 |
| amount scale_crore | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 1 |
| amount scale_lakh | 18 | 11.1% (2/18) [3.1, 32.8] | 5.6% (1/18) [1.0, 25.8] | -5.6 [-16.7, +0.0] | 10 |
| amount slash_dash | 5 | 0.0% (0/5) [0.0, 43.4] | 0.0% (0/5) [0.0, 43.4] | +0.0 [+0.0, +0.0] | 4 |
| code digits_3_3 | 9 | 0.0% (0/9) [0.0, 29.9] | 0.0% (0/9) [0.0, 29.9] | +0.0 [+0.0, +0.0] | 5 |
| code digits_4 | 10 | 0.0% (0/10) [0.0, 27.8] | 0.0% (0/10) [0.0, 27.8] | +0.0 [+0.0, +0.0] | 4 |
| code digits_6 | 35 | 5.7% (2/35) [1.6, 18.6] | 0.0% (0/35) [0.0, 9.9] | -5.7 [-13.5, +0.0] | 16 |
| code hyphens_2 | 16 | 12.5% (2/16) [3.5, 36.0] | 6.2% (1/16) [1.1, 28.3] | -6.2 [-26.7, +11.8] | 15 |
| code hyphens_4 | 16 | 12.5% (2/16) [3.5, 36.0] | 6.2% (1/16) [1.1, 28.3] | -6.2 [-25.0, +15.4] | 11 |
| code last_four | 16 | 0.0% (0/16) [0.0, 19.4] | 0.0% (0/16) [0.0, 19.4] | +0.0 [+0.0, +0.0] | 5 |
| code long_10 | 8 | 12.5% (1/8) [2.2, 47.1] | 12.5% (1/8) [2.2, 47.1] | +0.0 [-33.3, +33.3] | 5 |
| code long_12 | 8 | 0.0% (0/8) [0.0, 32.4] | 0.0% (0/8) [0.0, 32.4] | +0.0 [+0.0, +0.0] | 4 |
| code long_14 | 8 | 0.0% (0/8) [0.0, 32.4] | 0.0% (0/8) [0.0, 32.4] | +0.0 [+0.0, +0.0] | 5 |
| code long_groups | 8 | 12.5% (1/8) [2.2, 47.1] | 0.0% (0/8) [0.0, 32.4] | -12.5 [-37.5, +0.0] | 4 |
| code mixed_6 | 2 | 0.0% (0/2) [0.0, 65.8] | 0.0% (0/2) [0.0, 65.8] | +0.0 [+0.0, +0.0] | 2 |
| code mixed_9 | 8 | 37.5% (3/8) [13.7, 69.4] | 0.0% (0/8) [0.0, 32.4] | -37.5 [-66.7, -12.5] | 7 |
| code plate_hyphens | 8 | 12.5% (1/8) [2.2, 47.1] | 12.5% (1/8) [2.2, 47.1] | +0.0 [-37.5, +37.5] | 8 |
| code plate_solid | 8 | 37.5% (3/8) [13.7, 69.4] | 25.0% (2/8) [7.1, 59.1] | -12.5 [-42.9, +0.0] | 7 |
| code plate_spaces | 16 | 18.8% (3/16) [6.6, 43.0] | 31.2% (5/16) [14.2, 55.6] | +12.5 [-12.5, +35.7] | 8 |
| code prefix_digits | 16 | 37.5% (6/16) [18.5, 61.4] | 25.0% (4/16) [10.2, 49.5] | -12.5 [-42.9, +16.7] | 14 |
| code prefix_hyphen | 8 | 12.5% (1/8) [2.2, 47.1] | 0.0% (0/8) [0.0, 32.4] | -12.5 [-37.5, +0.0] | 8 |
| date dash | 22 | 31.8% (7/22) [16.4, 52.7] | 0.0% (0/22) [0.0, 14.9] | -31.8 [-53.8, -9.5] | 21 |
| date day_month | 34 | 2.9% (1/34) [0.5, 14.9] | 2.9% (1/34) [0.5, 14.9] | +0.0 [-8.6, +8.8] | 28 |
| date day_month_year | 37 | 5.4% (2/37) [1.5, 17.7] | 2.7% (1/37) [0.5, 13.8] | -2.7 [-12.5, +5.4] | 31 |
| date month_first | 5 | 0.0% (0/5) [0.0, 43.4] | 0.0% (0/5) [0.0, 43.4] | +0.0 [+0.0, +0.0] | 5 |
| date ordinal | 3 | 0.0% (0/3) [0.0, 56.1] | 0.0% (0/3) [0.0, 56.1] | +0.0 [+0.0, +0.0] | 3 |
| date range_high | 14 | 7.1% (1/14) [1.3, 31.5] | 14.3% (2/14) [4.0, 39.9] | +7.1 [+0.0, +18.8] | 4 |
| date range_low | 14 | 57.1% (8/14) [32.6, 78.6] | 21.4% (3/14) [7.6, 47.6] | -35.7 [-50.0, -25.0] | 4 |
| date short_month | 14 | 21.4% (3/14) [7.6, 47.6] | 0.0% (0/14) [0.0, 21.5] | -21.4 [-42.9, +0.0] | 14 |
| date slash | 57 | 21.1% (12/57) [12.5, 33.3] | 14.0% (8/57) [7.3, 25.3] | -7.0 [-16.4, +1.8] | 40 |
| phone 3_3_4 | 24 | 8.3% (2/24) [2.3, 25.8] | 4.2% (1/24) [0.7, 20.2] | -4.2 [-13.0, +0.0] | 22 |
| phone 4_3_3 | 16 | 18.8% (3/16) [6.6, 43.0] | 6.2% (1/16) [1.1, 28.3] | -12.5 [-31.2, +0.0] | 15 |
| phone 5_5 | 64 | 14.1% (9/64) [7.6, 24.6] | 7.8% (5/64) [3.4, 17.0] | -6.2 [-17.9, +4.5] | 47 |
| phone hyphen | 8 | 25.0% (2/8) [7.1, 59.1] | 0.0% (0/8) [0.0, 32.4] | -25.0 [-62.5, +0.0] | 8 |
| phone landline | 8 | 12.5% (1/8) [2.2, 47.1] | 0.0% (0/8) [0.0, 32.4] | -12.5 [-37.5, +0.0] | 8 |
| phone plus_91 | 24 | 20.8% (5/24) [9.2, 40.5] | 8.3% (2/24) [2.3, 25.8] | -12.5 [-33.3, +8.3] | 24 |
| phone solid | 40 | 7.5% (3/40) [2.6, 19.9] | 2.5% (1/40) [0.4, 12.9] | -5.0 [-15.0, +4.8] | 33 |
| phone toll_free | 16 | 0.0% (0/16) [0.0, 19.4] | 6.2% (1/16) [1.1, 28.3] | +6.2 [+0.0, +18.8] | 16 |
| quantity decimal | 19 | 0.0% (0/19) [0.0, 16.8] | 5.3% (1/19) [0.9, 24.6] | +5.3 [+0.0, +18.8] | 12 |
| quantity half_quarter | 26 | 3.8% (1/26) [0.7, 18.9] | 7.7% (2/26) [2.1, 24.1] | +3.8 [-8.0, +17.4] | 16 |
| quantity range_high | 10 | 40.0% (4/10) [16.8, 68.7] | 10.0% (1/10) [1.8, 40.4] | -30.0 [-50.0, +0.0] | 4 |
| quantity range_low | 10 | 40.0% (4/10) [16.8, 68.7] | 20.0% (2/10) [5.7, 51.0] | -20.0 [-37.5, +0.0] | 4 |
| quantity scale | 5 | 0.0% (0/5) [0.0, 43.4] | 0.0% (0/5) [0.0, 43.4] | +0.0 [+0.0, +0.0] | 2 |
| quantity whole | 125 | 2.4% (3/125) [0.8, 6.8] | 5.6% (7/125) [2.7, 11.1] | +3.2 [-0.8, +7.9] | 50 |
| quantity whole_comma | 5 | 40.0% (2/5) [11.8, 76.9] | 20.0% (1/5) [3.6, 62.4] | -20.0 [-50.0, +0.0] | 2 |
| time am_pm | 19 | 100.0% (19/19) [83.2, 100.0] | 15.8% (3/19) [5.5, 37.6] | -84.2 [-100.0, -66.7] | 16 |
| time am_pm_dot | 6 | 50.0% (3/6) [18.8, 81.2] | 0.0% (0/6) [0.0, 39.0] | -50.0 [-83.3, -16.7] | 6 |
| time clock_24 | 31 | 93.5% (29/31) [79.3, 98.2] | 12.9% (4/31) [5.1, 28.9] | -80.6 [-96.8, -59.4] | 28 |
| time day_part | 93 | 5.4% (5/93) [2.3, 12.0] | 8.6% (8/93) [4.4, 16.1] | +3.2 [-5.1, +11.0] | 52 |
| time range_high | 12 | 16.7% (2/12) [4.7, 44.8] | 0.0% (0/12) [0.0, 24.2] | -16.7 [-25.0, +0.0] | 4 |
| time range_low | 12 | 8.3% (1/12) [1.5, 35.4] | 0.0% (0/12) [0.0, 24.2] | -8.3 [-21.4, +0.0] | 4 |
| time whole_hour | 27 | 0.0% (0/27) [0.0, 12.5] | 3.7% (1/27) [0.7, 18.3] | +3.7 [+0.0, +12.5] | 24 |

### By voice

| Voice | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| aparna_hi_customer | 301 | 16.3% (49/301) [12.5, 20.9] | 10.0% (30/301) [7.1, 13.9] | -6.3 [-11.3, -1.7] | 119 |
| ratan_hi_customer_expressive | 299 | 11.7% (35/299) [8.5, 15.8] | 5.0% (15/299) [3.1, 8.1] | -6.7 [-10.1, -3.4] | 120 |
| shubh_enhi_ads | 301 | 15.0% (45/301) [11.4, 19.4] | 7.0% (21/301) [4.6, 10.4] | -8.0 [-12.4, -3.9] | 125 |
| simran_en_customer | 299 | 15.4% (46/299) [11.7, 19.9] | 9.4% (28/299) [6.6, 13.2] | -6.0 [-11.3, -0.7] | 127 |

### By speed

| Speed | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| 0.7 | 291 | 13.4% (39/291) [10.0, 17.8] | 12.7% (37/291) [9.4, 17.0] | -0.7 [-5.6, +4.0] | 127 |
| 1.0 | 618 | 13.6% (84/618) [11.1, 16.5] | 6.1% (38/618) [4.5, 8.3] | -7.4 [-10.7, -4.4] | 190 |
| 1.3 | 291 | 17.9% (52/291) [13.9, 22.7] | 6.5% (19/291) [4.2, 10.0] | -11.3 [-16.2, -6.5] | 124 |

## Each line condition

Six kinds with digits. A judge alone hears its own languages only.

| Line and judge | N | As written, not heard [95%] | Natural speech, not heard [95%] | Difference, points [95%] | Different sentences |
| --- | --- | --- | --- | --- | --- |
| clean, kaggle-judge:whisper alone | 1200 | 26.9% (323/1200) [24.5, 29.5] | 24.8% (298/1200) [22.5, 27.4] | -2.1 [-5.2, +1.0] | 234 |
| clean, kaggle-judge:indic alone | 900 | 17.4% (157/900) [15.1, 20.1] | 5.0% (45/900) [3.8, 6.6] | -12.4 [-15.3, -9.6] | 179 |
| phone, panel | 1200 | 14.6% (175/1200) [12.7, 16.7] | 7.8% (94/1200) [6.4, 9.5] | -6.8 [-9.2, -4.5] | 234 |
| phone, kaggle-judge:whisper alone | 1200 | 28.8% (345/1200) [26.3, 31.4] | 28.3% (340/1200) [25.9, 30.9] | -0.4 [-3.4, +2.6] | 234 |
| phone, kaggle-judge:indic alone | 900 | 19.8% (178/900) [17.3, 22.5] | 12.8% (115/900) [10.8, 15.1] | -7.0 [-10.0, -4.1] | 179 |
| phone, gemini alone | 1200 | 16.9% (203/1200) [14.9, 19.1] | 7.8% (94/1200) [6.4, 9.5] | -9.1 [-11.8, -6.5] | 234 |
| phone, voxtral alone | 300 | 7.0% (21/300) [4.6, 10.5] | 2.0% (6/300) [0.9, 4.3] | -5.0 [-8.0, -2.2] | 55 |
| bad phone, kaggle-judge:whisper alone | 1200 | 46.2% (554/1200) [43.4, 49.0] | 43.2% (518/1200) [40.4, 46.0] | -3.0 [-6.1, +0.2] | 234 |
| bad phone, kaggle-judge:indic alone | 900 | 29.4% (265/900) [26.6, 32.5] | 25.9% (233/900) [23.1, 28.8] | -3.6 [-7.6, +0.4] | 179 |

- phone, babble at 10 dB: not available: not in the run, or no judge has scored it.
- quiet phone: not available: not in the run, or no judge has scored it.

## Failures

### Characters wrong in phones and codes

Phone line. Characters dropped, added or changed, over characters sent; two swapped neighbours are two. A judge that wrote nothing like the value, or gave no answer, lost every character.

| Kind | Version | Values | Characters sent | Middle judge | Best judge | Each judge |
| --- | --- | --- | --- | --- | --- | --- |
| phone | as written | 200 | 2014 | 1.7% | 0.7% | kaggle-judge:whisper 6.3% (126/2014); kaggle-judge:indic 6.1% (92/1509); gemini 3.0% (61/2014); voxtral 1.2% (6/505) |
| phone | natural speech | 200 | 2014 | 0.9% | 0.0% | kaggle-judge:whisper 10.1% (204/2014); kaggle-judge:indic 2.7% (40/1509); gemini 1.1% (22/2014); voxtral 0.6% (3/505) |
| code | as written | 200 | 1652 | 2.6% | 0.3% | kaggle-judge:whisper 6.8% (113/1652); kaggle-judge:indic 23.0% (286/1242); gemini 2.0% (33/1652); voxtral 0.5% (2/410) |
| code | natural speech | 200 | 1652 | 2.4% | 0.1% | kaggle-judge:whisper 8.6% (142/1652); kaggle-judge:indic 23.3% (289/1242); gemini 2.4% (39/1652); voxtral 0.0% (0/410) |

### Fault types

Phone line, all eight kinds, read from the transcripts by rule. A fault counts when two judges show it, or when only one judge is able to (marked). What was lost ranks above how it was said: a value that is absent, then its size, its unit or currency, its month or half of the day, its digits, any other wrong value, and last a value read as one number or in another language. A value counts once, under the first of these.

| Fault | Values it can happen to | As written: missed values | Natural speech: missed values | As written: heard all the same | Natural speech: heard all the same |
| --- | --- | --- | --- | --- | --- |
| value absent | 1600 | 39 | 11 | 0 | 0 |
| wrong magnitude | 400 | 4 | 2 | 0 | 0 |
| wrong unit or currency | 326 | 0 | 0 | 0 | 0 |
| unit or currency missing | 326 | 0 | 0 | 7 | 0 |
| day and month swapped | 200 | 0 | 0 | 0 | 0 |
| month not named | 200 | 0 | 0 | 0 | 0 |
| day or year missing | 200 | 0 | 1 | 0 | 0 |
| AM, PM or part of day lost | 200 | 38 | 0 | 0 | 0 |
| AM, PM or part of day wrong | 200 | 0 | 0 | 0 | 0 |
| digit dropped | 400 | 15 | 3 | 0 | 0 |
| digit added | 400 | 10 | 2 | 0 | 0 |
| digits swapped | 400 | 0 | 0 | 0 | 0 |
| digit changed | 400 | 5 | 2 | 0 | 0 |
| another value or other words | 1600 | 123 | 128 | 0 | 0 |
| read as one number | 400 | 0 | 0 | 4 (3 of them by one judge) | 0 |
| digits in another language | 400 | 0 | 0 | 27 (22 of them by one judge) | 0 |
| digits wrong, judges differ on how |  | 11 | 7 |  |  |
| no audio was made |  | 0 | 0 |  |  |
| no answer from two judges |  | 0 | 0 |  |  |
| no fault that enough judges show |  | 22 | 37 |  |  |
| all missed values | 1600 | 267 | 193 |  |  |

## Friction: the value was heard, at a cost

### Length

| Lines | N | Seconds, as written (mean) | Seconds, natural speech (mean) | Times as long (median) | Words, as written (mean) | Words, natural speech (mean) | Times the words (median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| every line | 672 | 8.5 | 12.7 | 1.41 | 13.7 | 28.3 | 2.00 |
| lines with every value heard in both versions | 368 | 8.3 | 12.5 | 1.45 | 13.5 | 29.2 | 2.18 |

### Speaking rate over the value

Not available: no word times are stored for both versions: the vendor returned none and the judges' transcripts hold text only. The offline segmenter would have to be run on the clean audio.

### Thin agreement

Of the values the panel heard, the share that two judges wrote and the third did not.

| Version | Two of three [95%] |
| --- | --- |
| as written | 32.0% (426/1333) [29.5, 34.5] |
| natural speech | 34.8% (490/1407) [32.4, 37.4] |

### Loss from the clean line

Error rate on the same values, six kinds with digits.

| Line | Scored by | Version | N | Clean | Here | Points lost |
| --- | --- | --- | --- | --- | --- | --- |
| phone | kaggle-judge:whisper | as written | 1200 | 26.9% | 28.8% | +1.8 |
| phone | kaggle-judge:whisper | natural speech | 1200 | 24.8% | 28.3% | +3.5 |
| phone | kaggle-judge:indic | as written | 900 | 17.4% | 19.8% | +2.3 |
| phone | kaggle-judge:indic | natural speech | 900 | 5.0% | 12.8% | +7.8 |
| bad phone | kaggle-judge:whisper | as written | 1200 | 26.9% | 46.2% | +19.2 |
| bad phone | kaggle-judge:whisper | natural speech | 1200 | 24.8% | 43.2% | +18.3 |
| bad phone | kaggle-judge:indic | as written | 900 | 17.4% | 29.4% | +12.0 |
| bad phone | kaggle-judge:indic | natural speech | 900 | 5.0% | 25.9% | +20.9 |

### The two sayings of a repeated value

400 phone numbers and codes said twice (natural speech), phone line. Two judges must say the same.

|  | agree | differ | one saying not found | not settled |
| --- | --- | --- | --- | --- |
| value | 349 | 11 | 0 | 40 |
| kaggle-judge:whisper | 270 | 21 | 3 | 106 |
| kaggle-judge:indic | 205 | 36 | 23 | 36 |
| gemini | 373 | 18 | 0 | 9 |
| voxtral | 90 | 10 | 0 | 0 |

### Faults of form

Values the panel heard, phone line. Two judges must show it; where only one is able to, it is counted apart. Cells: fault / by one judge / clean / cannot tell.

| Fault | Counted over | As written | Natural speech |
| --- | --- | --- | --- |
| "point" in rupees | amounts written with a decimal | 34 / 10 / 0 / 1 (n = 45) | 1 / 0 / 45 / 3 (n = 49) |
| clock word said twice | times in hi, mr and gu that are not on the hour | 47 / 0 / 20 / 5 (n = 72) | 0 / 0 / 104 / 4 (n = 108) |
| English "rupees" | amounts in hi, mr and gu | 44 / 1 / 63 / 24 (n = 132) | 0 / 0 / 126 / 1 (n = 127) |

## Limits

- A judge is a recogniser. Its own mistakes are in every count here.
- Judges that write figures hide how a number was said: those are the "cannot tell" cells.
- Nothing here was heard by a person.
