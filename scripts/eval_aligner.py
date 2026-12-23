"""Compare the offline segmenter with the neural (MMS_FA) aligner.

    uv run python scripts/eval_aligner.py                       # the clips under data/eval
    uv run python scripts/eval_aligner.py --reference-timing t.json --audio a.wav --text "..."
    uv run python scripts/eval_aligner.py --fetch-arctic 40 --manifest out/arctic/manifest.json

Each aligner runs in its own process, so the peak memory figures are separate. The edge difference between
the two aligners is disagreement, not error: neither is the truth.
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from voice_ai.audio import read_wav
from voice_ai.contracts import Timing
from voice_ai.quality.accuracy import alignment_error
from voice_ai.timing.aligners import get_aligner
from voice_ai.timing.neural import voiced_frames
from voice_ai.timing.segmenter import HOP_S, extract_features
from voice_ai.timing.textgrid import write_textgrid

ROOT = Path(__file__).resolve().parents[1]
ALIGNERS = ("segmenter", "mms")
ARCTIC = "http://festvox.org/cmu_arctic/cmu_arctic/cmu_us_ksp_arctic"


def load_manifest(path: Path) -> list[dict]:
    clips = json.loads(path.read_text("utf-8"))
    for c in clips:
        c["path"] = str(path.parent / c["file"])
        if "reference" in c:
            c["reference"] = str(path.parent / c["reference"])
    return clips


def run_one(name: str, clips: list[dict]) -> list[dict]:
    """In a child process: align every clip with one aligner."""
    aligner = get_aligner(name)
    load_s = 0.0
    if name == "mms":
        from voice_ai.timing.neural import _model

        t = time.perf_counter()
        _model()
        load_s = time.perf_counter() - t
    out = []
    for c in clips:
        cpu, wall = time.process_time(), time.perf_counter()
        timing = aligner.align(Path(c["path"]), c["text"], c["language"])
        out.append(
            {
                "cpu_s": time.process_time() - cpu,
                "wall_s": time.perf_counter() - wall,
                "load_s": load_s,
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "timing": timing.model_dump(mode="json"),
            }
        )
    return out


def run(name: str, clips: list[dict]) -> list[dict]:
    child = subprocess.run(
        [sys.executable, __file__, "--child", name],
        input=json.dumps(clips),
        capture_output=True,
        text=True,
    )
    if child.returncode:
        raise SystemExit(f"{name} failed:\n{child.stderr[-2000:]}")
    return json.loads(child.stdout.splitlines()[-1])


def doubtful_words(timing: Timing, audio_path: str) -> tuple[int, int]:
    """(words shorter than 40 ms, words with no voiced frame)."""
    voiced = voiced_frames(extract_features(*read_wav(audio_path)))
    short = sum(w.duration < 0.040 for w in timing.words)
    unvoiced = sum(not voiced[round(w.start / HOP_S) : round(w.end / HOP_S)].any() for w in timing.words)
    return short, unvoiced


def edges(timing: Timing) -> np.ndarray:
    return np.array([[w.start, w.end] for w in timing.words])


def evaluate(clips: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {name: run(name, clips) for name in ALIGNERS}
    print(f"model load: {results['mms'][0]['load_s']:.1f} s (not counted below)")
    print(
        f"{'clip':18}{'aligner':10}{'dur_s':>6}{'cpu_s':>7}{'wall_s':>7}{'RTF':>6}{'rss_MB':>8}"
        f"{'words':>6}{'<40ms':>6}{'unvoiced':>9}{'diff_ms':>8}"
    )
    totals = {n: np.zeros(6) for n in ALIGNERS}  # duration, cpu, wall, words, short, unvoiced
    diffs, refs = [], {n: [] for n in ALIGNERS}
    for i, clip in enumerate(clips):
        data, sr = read_wav(clip["path"])
        duration = len(data) / sr
        timings = {n: Timing.model_validate(results[n][i]["timing"]) for n in ALIGNERS}
        diff = np.abs(edges(timings["segmenter"]) - edges(timings["mms"])) * 1000
        diffs.extend(diff.ravel())
        for name, timing in timings.items():
            r = results[name][i]
            short, unvoiced = doubtful_words(timing, clip["path"])
            totals[name] += (duration, r["cpu_s"], r["wall_s"], len(timing.words), short, unvoiced)
            print(
                f"{clip['file']:18}{name:10}{duration:6.1f}{r['cpu_s']:7.2f}{r['wall_s']:7.2f}"
                f"{r['wall_s'] / duration:6.2f}{r['peak_rss_mb']:8.0f}{len(timing.words):6}{short:6}"
                f"{unvoiced:9}{diff.mean():8.0f}"
            )
            write_textgrid(timing, out_dir / f"{Path(clip['file']).stem}.{name}.TextGrid", duration)
            if "reference" in clip:
                truth = Timing.model_validate_json(Path(clip["reference"]).read_text("utf-8"))
                e = np.abs(edges(timing) - edges(truth)).ravel() * 1000
                refs[name].extend(e)
    print()
    for name, (dur, cpu, wall, words, short, unvoiced) in totals.items():
        peak = max(r["peak_rss_mb"] for r in results[name])
        print(
            f"{name}: {dur:.0f} s of audio, {cpu:.1f} CPU s, {wall:.1f} wall s (RTF {wall / dur:.2f}), "
            f"peak RSS {peak:.0f} MB, {words:.0f} words, {short:.0f} under 40 ms, {unvoiced:.0f} unvoiced"
        )
        if refs[name]:
            e = np.array(refs[name])
            print(
                f"{name}: against the automatic reference labels, median {np.median(e):.0f} ms, "
                f"p90 {np.percentile(e, 90):.0f} ms over {e.size} word edges"
            )
    print(
        f"word edges, segmenter against mms: mean {np.mean(diffs):.0f} ms, median {np.median(diffs):.0f} ms, "
        f"p90 {np.percentile(diffs, 90):.0f} ms over {len(diffs)} edges"
    )
    print(f"TextGrids in {out_dir}")


def score(reference: Path, audio: Path, text: str, language: str, out_dir: Path) -> None:
    truth = Timing.model_validate_json(reference.read_text("utf-8"))
    clip = [{"path": str(audio), "text": text, "language": language}]
    out_dir.mkdir(parents=True, exist_ok=True)
    data, sr = read_wav(audio)
    for name in ALIGNERS:
        timing = Timing.model_validate(run(name, clip)[0]["timing"])
        write_textgrid(timing, out_dir / f"{audio.stem}.{name}.TextGrid", len(data) / sr)
        try:
            e = alignment_error(timing, truth)
        except ValueError as err:
            raise SystemExit(f"cannot score against {reference.name}: {err}") from None
        print(
            f"{name}: word-boundary error median {e['median_ms']:.1f} ms, p90 {e['p90_ms']:.1f} ms "
            f"over {e['n_boundaries']:.0f} edges"
        )


# --- CMU ARCTIC, speaker KSP (Indian English) ------------------------------------------------------


def _utt_words(utt: str) -> list[tuple[str, list[dict]]]:
    """(word, syllables with times) from a Festival utterance file."""
    items: dict[int, dict[str, str]] = {}
    relations: dict[str, dict[int, tuple[int, ...]]] = {}
    mode = relation = None
    for line in utt.splitlines():
        if line == "Stream_Items":
            mode = "items"
        elif line.startswith("Relation "):
            mode, relation = "relation", line.split()[1]
            relations[relation] = {}
        elif line.startswith("End_of"):
            mode = None
        elif mode == "items":
            number, rest = line.split(" ", 1)
            found = re.findall(r' ; (\w+) ("(?:[^"\\]|\\.)*"|\S+)', f" ; {rest} ")
            items[int(number)] = {k: v.strip('"') for k, v in found}
        elif mode == "relation":
            node, *link = map(int, line.split())
            relations[relation][node] = tuple(link)  # item, up, down, next, previous
    segments = sorted((items[v[0]] for v in relations["Segment"].values()), key=lambda s: float(s["end"]))
    starts = dict(zip(map(id, segments), [0.0] + [float(s["end"]) for s in segments], strict=False))
    tree = relations["SylStructure"]

    def children(node):
        child = tree[node][2]
        while child:
            yield child
            child = tree[child][3]

    roots = {v[0]: n for n, v in tree.items() if v[1] == 0}
    words = relations["Word"]
    node = next(n for n, v in words.items() if v[4] == 0)
    out = []
    while node:
        item = words[node][0]
        syllables = []
        for syl in children(roots[item]):
            segs = [items[tree[c][0]] for c in children(syl)]
            vowel = next((s for s in segs if s["name"][0] in "aeiou"), segs[0])
            syllables.append(
                {
                    "start": starts[id(segs[0])],
                    "end": float(segs[-1]["end"]),
                    "nucleus_start": starts[id(vowel)],
                    "nucleus_end": float(vowel["end"]),
                }
            )
        out.append((items[item]["name"], syllables))
        node = words[node][3]
    return out


def fetch_arctic(count: int, manifest: Path) -> None:
    def get(name: str) -> bytes:
        with urllib.request.urlopen(f"{ARCTIC}/{name}", timeout=40) as response:
            return response.read()

    out = manifest.parent
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for uid, text in re.findall(r'\( (arctic_a\d+) "(.*)" \)', get("etc/txt.done.data").decode()):
        if len(clips) >= count:
            break
        if len(text) < 30 or not re.fullmatch(r"[A-Za-z ,.'?!;-]+", text):
            continue
        written = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*", text)
        said: list[list] = []
        for name, syllables in _utt_words(get(f"festival/utts/{uid}.utt").decode()):
            if said and (name.startswith("'") or name == "n't"):  # Festival splits contractions
                said[-1][0] += name
                said[-1][1].extend(syllables)
            else:
                said.append([name, syllables])
        if [w.lower() for w, _ in said] != [w.lower() for w in written]:
            continue
        (out / f"{uid}.wav").write_bytes(get(f"wav/{uid}.wav"))
        position, words, syls = 0, [], []
        for i, (word, (_, syllables)) in enumerate(zip(written, said, strict=True)):
            a = text.index(word, position)
            position = a + len(word)
            words.append(
                {
                    "text": word,
                    "char_start": a,
                    "char_end": position,
                    "start": syllables[0]["start"],
                    "end": syllables[-1]["end"],
                }
            )
            syls += [{"akshara": word, "word_index": i, **s} for s in syllables]
        timing = Timing(words=words, syllables=syls, source="cmu-arctic-ehmm")
        (out / f"{uid}.ref.json").write_text(timing.model_dump_json(indent=1) + "\n", "utf-8")
        clips.append(
            {
                "file": f"{uid}.wav",
                "language": "en-IN",
                "text": text,
                "source": f"CMU ARCTIC KSP {uid}",
                "reference": f"{uid}.ref.json",
            }
        )
        time.sleep(0.2)  # a small old server
    manifest.write_text(json.dumps(clips, indent=2) + "\n", "utf-8")
    print(f"wrote {len(clips)} clips to {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, action="append", help="default: data/eval/*/manifest.json")
    p.add_argument("--out", type=Path, default=ROOT / "out" / "eval_aligner")
    p.add_argument("--reference-timing", type=Path, help="a Timing JSON to score both aligners against")
    p.add_argument("--audio", type=Path)
    p.add_argument("--text", help="the spoken text, or a file holding it")
    p.add_argument("--language", default="hi-IN")
    p.add_argument("--fetch-arctic", type=int, metavar="N", help="download N sentences to --manifest")
    p.add_argument("--child", choices=ALIGNERS, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        print(json.dumps(run_one(a.child, json.load(sys.stdin))))
    elif a.fetch_arctic:
        if not a.manifest:
            p.error("--fetch-arctic needs --manifest")
        fetch_arctic(a.fetch_arctic, a.manifest[0])
    elif a.reference_timing:
        if not a.audio or not a.text:
            p.error("--reference-timing needs --audio and --text")
        text = Path(a.text).read_text("utf-8").strip() if a.text.endswith(".txt") else a.text
        score(a.reference_timing, a.audio, text, a.language, a.out)
    else:
        manifests = a.manifest or sorted((ROOT / "data" / "eval").glob("*/manifest.json"))
        evaluate([c for m in manifests for c in load_manifest(m)], a.out)


if __name__ == "__main__":
    main()
