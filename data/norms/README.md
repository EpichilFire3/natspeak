# Human prosody norms (read speech)

`human_norms.json`: per language, percentiles (p10, p25, median, p75, p90, n) of pauses and rates; the `method`
field says how. `human_norms.csv`: one row per word boundary (all commas and sentence ends; at most 2,000 other
boundaries per language and type) and per number group. Rebuild: `docs/kaggle.md`.

## Headline numbers (Silero VAD; a pause is 150 ms or more)

| | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| Utterances / hours | 2,356 / 7.4 | 2,618 / 9.5 | 3,356 / 9.5 | 4,253 / 6.8 |
| Commas followed by a pause | 41% | 69% | 30% | 46% |
| Comma pause, all commas, median ms (n) | 40 (2,019) | 280 (1,814) | 0 (2,759) | 130 (1,514) |
| Comma pause when there is one, median ms (n) | 350 (822) | 360 (1,245) | 260 (817) | 290 (698) |
| Sentence end inside a clip, when paused, median ms (n) | 410 (226) | 440 (250) | 290 (184) | 355 (8, too few) |
| Articulation rate, median syl/s (p10 to p90) | 5.0 (4.1 to 6.4) | 5.2 (4.2 to 6.4) | 5.8 (4.9 to 6.8) | 4.4 (3.4 to 5.5) |
| Number words, syl/s / number digits, syl/s | 3.8 / 4.4 | 4.0 / 4.4 | 3.8 / 4.8 | 3.8 / none |

For targets: when human readers pause at a comma they pause about 260 to 360 ms, and they often do not pause at
all. Numbers are read more slowly than the words around them (median ratio 0.64 to 0.93). Most have no pause
before them: 4% to 29% do, which in hi and mr is about twice the share at ordinary unpunctuated boundaries
(`numbers.*.silence_before_ms.share_paused` against `pause_at_unpunctuated_boundary.share_paused`).

## Source and licence

- hi-IN, mr-IN, gu-IN: [FLEURS](https://huggingface.co/datasets/google/fleurs) train and dev, CC-BY 4.0,
  Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech" (2022). Only
  measurements are stored here, no audio or text.
- en-IN: Mozilla Common Voice English (CC0), clips whose accent is "India and South Asia (India, Pakistan, Sri
  Lanka)", from the third-party mirror `WillHeld/india_accent_cv` (the mirror declares no licence of its own);
  the first 3 of its 34 files. Speaker ids were used only to cap and balance speakers and are not stored.

## Caveats

- Read speech, not call-centre or conversational speech. FLEURS sentences are translated encyclopedic text.
  Numbers there are years and quantities, not phone numbers, account codes or amounts said to a customer.
- FLEURS has no speaker ids, so readers cannot be balanced; a few readers may dominate.
- The en-IN group is "South Asia" as the speakers labelled it, not only India; the sentences are short and have
  almost no digits or sentence breaks.
- Syllables are vowel groups in romanised text: approximate, and the error differs by language, so compare rates
  between languages with care.
- Boundaries come from a CTC aligner (20 ms frames) with no hand-labelled check. The VAD and an energy detector
  agree on the medians to within about 30 ms (`*_energy` fields).
- Gujarati pause share rises with recording quality (18% to 44% of commas from the lowest to the highest third of
  dynamic range), so its pauses may be undercounted. Hindi and en-IN are flat; Marathi rises less (56% to 77%).
- The number-word list includes words that are sometimes not numbers (only a lone "one" is excluded).
