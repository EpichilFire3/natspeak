# Benchmark utterances

What a voice application might say on a call, with the ground truth of what the listener must get right.
One JSON object per line in `hi.jsonl`, `mr.jsonl`, `gu.jsonl` and `en.jsonl` (hi-IN, mr-IN, gu-IN, en-IN):
30 lines each, hand-written. Each language has its own situations: the tests reject files that share more
than 8 (scenario, span order) pairs at the same index, or more than 18 in any order. The twelve scenarios
and eight span kinds are shared by design, so this measures shape, not meaning.

**Everything here is invented.** The people, companies, addresses, account numbers and codes are
fictional. India reserves no range of fictional phone numbers, so a number here could belong to someone:
never dial or message any of them.

- Fields are those of `Utterance` in `src/natspeak/contracts/models.py`, plus `tags`.
- Span values are canonical (see `SpanKind`). For names and addresses the value is the text itself.
- Numeric dates are day/month/year, as written in India: 09/01/2027 is 9 January.
- A time span includes its day part ("शाम 6:30 बजे"), so the 24-hour value can be read from the span.
- A quantity span covers the number only; the unit stays in the text.
- Tags mark deliberate hard cases: `confusable_number`, `lakh_crore`, `paise`, `mixed_code`,
  `repeated_digits`, `near_hour`, `date_swap`, `name_confusable`.
- Every line has `needs_native_review: true`.

```
uv run python -m natspeak.bench.data --stats
```

`validate()` also reads each span back from the text and rejects a value that differs or an impossible date.

`natspeak.bench.data` offers `load(language)`, `load_items(language)` (keeps the tags), `validate()` and
`generate(language, n, seed, scenarios=None)`, which fills the three templates per scenario per language
in `src/natspeak/bench/templates.py` with seeded values.
