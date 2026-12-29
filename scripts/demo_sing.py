"""Two original four-bar tracks, Hindi and Marathi. Writes WAVs and checks.md to out/sing/.

    uv run python scripts/demo_sing.py                                              # synthetic voice, free
    KIT_CACHE_MODE=record uv run python scripts/demo_sing.py -p elevenlabs          # real voice, paid once

After the first real run the answers are cached, so the default replay mode repeats it for nothing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from natspeak.audio import write_wav
from natspeak.sing.track import make_track

# Lyrics and tunes were written for this demo. NEEDS_NATIVE_REVIEW
SONGS = {
    "hi_rain": dict(
        language="hi-IN", tempo_bpm=92,
        sargam="SR G P - | PM G R . | GM P D - | PG RG S -",
        lyrics="बारिश आई, चाय बनाओ, खिड़की खोलो, गीत सुना~ओ।",
    ),
    "mr_tea": dict(
        language="mr-IN", tempo_bpm=84,
        sargam="Sg m P - | Pm g R . | mP n P - | m gR S -",
        lyrics="पाऊस आला, मातीचा वास, गरम चहा, गोड हा~ तास।",
    ),
}
COLUMNS = {
    "pitch_median_cents": "Pitch error, median (cents)", "pitch_worst_note_cents": "Worst note (cents)",
    "onset_median_ms": "Onset error, text only: median (ms)", "onset_max_ms": "max (ms)",
    "inword_median_ms": "Onset error, inside known words: median (ms)", "inword_max_ms": "max (ms)",
    "inword_within_30ms": "within 30 ms", "inword_count": "vowels measured", "clicks": "Clicks",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--provider", action="append", help="repeat for more; default synthetic")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/sing"))
    args = ap.parse_args()
    lines = ["| Track | " + " | ".join(COLUMNS.values()) + " |", "| --- " * (len(COLUMNS) + 1) + "|"]
    for provider in args.provider or ["synthetic"]:
        for name, song in SONGS.items():
            for preset in ("robot", "smooth"):
                track = make_track(**song, provider=provider, preset=preset)
                stem = f"{name}_{provider}_{preset}"
                write_wav(args.out / f"{stem}_vocal.wav", track.sung.audio, track.sung.sr)
                write_wav(args.out / f"{stem}.wav", track.mixed, track.sung.sr)
                lines.append(f"| {stem} | " + " | ".join(f"{track.checks[c]:.1f}" for c in COLUMNS) + " |")
    table = "\n".join(lines) + "\n"
    (args.out / "checks.md").write_text(table, "utf-8")
    print(table)


if __name__ == "__main__":
    main()
