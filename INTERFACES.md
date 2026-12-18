# Module interfaces (agreed before the parallel build)

Modules use each other through these signatures.
All paths are under `src/voice_ai/`. Audio arrays are mono float32 in [-1, 1].

| Module | Owner | Public API |
| --- | --- | --- |
| `audio.py` | A | `read_wav(path) -> (np.ndarray, int)`, `write_wav(path, audio, sr)` (float32 WAV, atomic), `sha256_file(path) -> str` |
| `config.py` | A | `Settings` (fields `sarvam_api_key`, `elevenlabs_api_key` as `SecretStr \| None`, `google_application_credentials`, `kit_cache_mode`, `kit_max_spend_inr`, `kit_max_chars_sarvam`, `kit_max_chars_elevenlabs`, `cache_dir`), `get_settings()` |
| `cache/store.py` | A | `request_hash(req: SynthRequest, adapter_version: str) -> str`; `CacheMiss`; `CacheStore(root, mode)`; `cached_synth(provider, req, store) -> SynthResult` |
| `cost/guard.py` | A | `load_prices()`, `estimate_inr(provider, model, n_chars) -> float`, `CostGuard`, `OverBudget` |
| `cli.py` | A | Typer `app`; imports other modules lazily inside each command |
| `providers/registry.py` | B | `get_provider(name, **kw) -> Provider`, `available() -> list[str]`; aliases `local` -> `local_espeak` |
| `providers/synthetic.py` | B | `SyntheticProvider(out_dir=None, seed=0)`; result always has `provider_timing`; params `pitch` (semitones, works), `pace` (works), `loudness` (ignored), `pitch_spans` list of `[char_start, char_end, semitones]` |
| `providers/sarvam_stt.py` | B | `SarvamSTT().transcribe(audio_path, language) -> list[SttWord]`; `SttWord(text, start, end)` |
| `analysis/measures.py` | C | `find_pauses(audio, sr, min_s=0.15) -> list[(start, end)]`, `f0_track(audio, sr) -> (times, hz)` (0 = unvoiced), `measure_clip(audio, sr, n_syllables=None) -> dict[str, float]` |
| `analysis/probe.py` | C | `load_plan(path)`, `expand_plan(plan, items) -> list[ProbeCall]` (has `.request`), `run_probe(plan_path, out_dir, provider_override=None, dry_run=False) -> ProbeSummary` |
| `text/normalize.py` | D | `normalize(text, language) -> NormalizedText(text, latin_words)` |
| `text/akshara.py` | D | `split_aksharas(word) -> list[str]` (`"".join` gives the word back) |
| `text/schwa.py` | D | `syllables(word, language) -> list[str]` (spoken syllables, after schwa deletion; never empty for a word), `syllable_count(word, language) -> int` |
| `text/phrasing.py` | D | `suggest_phrases(text, language) -> str` (inserts `//`) |
| `text/tokens.py` | D | `tokenize_words(text) -> list[(word, char_start, char_end)]` (no punctuation; Devanagari and Latin) |
| `data/testset/*.jsonl` | D | `text/testset.py`: `load_testset(root="data/testset") -> list[TestItem]` |
| `timing/aligners.py` | D | `SegmenterAligner()`, `SaarasSttAligner(stt=None)`, `ElevenLabsCharAligner(timing)`; `get_aligner(name)` with names `segmenter`, `saaras`, `elevenlabs` |
| `timing/textgrid.py` | D | `write_textgrid(timing, path, duration_s)`, `read_textgrid(path) -> Timing` |
| `quality/clicks.py` | A | `detect_clicks(audio, sr, joins=()) -> CheckResult` |
| `quality/loudness.py` | A | `measure_lufs(audio, sr)`, `true_peak_dbfs(audio, sr)`, `normalise_loudness(audio, sr, target=-16.0, peak=-1.0) -> np.ndarray`, `check_loudness`, `check_peak` |
| `quality/accuracy.py` | A | `pause_accuracy(requested_s, measured_s)`, `pitch_shift_accuracy(requested_st, measured_st)`, `alignment_error(pred: Timing, truth: Timing) -> dict` (median_ms, p90_ms), `pitch_error_cents(times, hz, target_hz)`, `onset_error_ms(onsets, targets)` |
| `quality/report.py` | A | `check_dir(path) -> list[QualityReport]`, `write_report(reports, out_dir)` |
| `warp/markup.py` | F | `parse(text) -> MarkupDoc`, `render(doc) -> str`, `MarkupError(message, position)` |
| `warp/world_backend.py`, `psola_backend.py` | F | `WorldBackend()`, `PsolaBackend()`, `get_backend(name="world")` |
| `warp/apply.py` | F | `apply_markup(audio, sr, timing, doc, config=WarpConfig(), backend=None) -> WarpResult(audio, sr, timing, joins, warnings)`; `timing` is the warped timing |

Adding helpers is fine. Changing a signature needs an entry in `CONTRACT_CHANGES.md` and a note in your report.
