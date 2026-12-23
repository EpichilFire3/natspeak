# CMU ARCTIC, speaker KSP (Indian English)

Three sentences read by a male Indian English speaker, with reference timings.

- Source: [CMU ARCTIC](http://www.festvox.org/cmu_arctic/), voice `cmu_us_ksp_arctic`. Fetched 2026-12-24.
- Licence: free for any use, with conditions; the full notice is in `COPYING` (Copyright (c) Carnegie Mellon
  University).
- The audio is unchanged. The prompts come from out-of-copyright books, chosen by the corpus authors.
- `*.ref.json` is derived from the corpus's `festival/utts/*.utt` files. Their segment times were produced
  **automatically** (EHMM labelling), not by hand, so agreement with them is not accuracy.

The comparison in the aligner report used the first 40 usable sentences. To fetch them again:
`uv run python scripts/eval_aligner.py --fetch-arctic 40 --manifest out/arctic/manifest.json`
