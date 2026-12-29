# Warp CPU cost

CPU seconds per second of input audio; below 1 means faster than real time on one core.

| Backend | Clip (s) | Analysis | Resynthesis | Full warp |
| --- | --- | --- | --- | --- |
| WORLD | 3.4 | 0.613 | 0.052 | 0.647 |
| WORLD | 10.8 | 0.716 | 0.052 | 0.766 |
| WORLD | 21.8 | 0.740 | 0.047 | 0.567 |
| PSOLA | 3.4 | 0.187 | 0.077 | 0.240 |
| PSOLA | 10.8 | 0.107 | 0.026 | 0.112 |
| PSOLA | 21.8 | not measured | not measured | not measured |

- **Main cost:** WORLD's analysis. On the two clips measured with both, PSOLA's full warp took about 15-40% of
  WORLD's CPU time.
- **Machine:** AMD Ryzen 5 5500U, 12 threads, Linux. Load average was 10.6 at the start and 11.6 at the end,
  because other jobs were running.
- **Method:** process time, not elapsed time; one timed call after one warm-up; 24 kHz synthetic speech.
- **Precision:** rough. The 21.8 s WORLD warp came out cheaper than its own analysis, which can only be noise
  from the shared CPU.
- **Not measured:** PSOLA at 21.8 s hit the run's 150 s limit.
- **Code version:** measured before the last fixes to pause cutting and to sample rates under 16 kHz. Those do
  not change the analysis or resynthesis of 24 kHz audio.

Full warp covers all five tag types and loudness normalisation. To repeat this on an idle machine, run
`uv run python -m natspeak.warp.perf`; raise `REPEATS` in that file for a steadier median.
