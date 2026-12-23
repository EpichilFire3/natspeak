# FLEURS clips

Nine clips of read speech, three each of Hindi, Marathi and Gujarati, for checking the aligners on real voices.

- Source: [google/fleurs](https://huggingface.co/datasets/google/fleurs), configs `hi_in`, `mr_in`, `gu_in`,
  dev split. Fetched 2026-12-24 from the start of each `audio/dev.tar.gz`.
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Attribution: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech",
  2022 (Google).
- The audio is unchanged; files are renamed. `manifest.json` gives the original name, sentence id and gender,
  and the dataset's `raw_transcription` column as the text.

The sentences are the dataset's own, not ours. There are no word or syllable timings.
