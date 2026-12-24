"""Build the blind by-ear check in site/check/ from scored benchmark runs.

uv run python scripts/build_check.py --run out/bench/test-sarvam [--run <another folder> ...] --out site/check

Free and offline; nothing is scored here. Written: clips/, manifest.js (all the page needs) and key.json (what
each trial really is; the page never loads it). The page itself (index.html, style.css, app.js) is edited by
hand in site/check/; with another --out it is copied. The same runs give the same trials in the same order.

What is asked, on the phone channel, from the strict panel's scores in <run>/rows.jsonl:
- B: every value where `adaptive` and `level0` differ. Both clips are trials.
- A: every value where `adaptive` and `redraw` differ. Both clips are trials. A clip in A and B is asked once.
- Calibration, per language: up to 6 values that `adaptive` and `level0` both had heard and up to 6 that both
  had missed, drawn with a fixed seed from the values not in A or B. One clip each; the two arms take turns.

The clips are the channel copies `pkit bench export` writes to <run>/judge/audio. A copy that is not there is
made here with the same function, for the wanted clips only, and not kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site/check"
PAGE = ("index.html", "style.css", "app.js")

SEED = 20261224
LANGS = ("hi", "mr", "gu", "en")
CHANNEL = "phone"
CLAIMS = {"B": ("adaptive", "level0"), "A": ("adaptive", "redraw")}
SAMPLE = 6  # calibration values of each sort, per language
APART = 5  # clips of one line are kept this many trials apart where the set allows it
BITRATE, RATE = "48k", 16000  # as in build_listening.py: 16 kHz MP3 plays everywhere, 8 kHz MP3 does not


def digest(*parts) -> str:
    return hashlib.sha256("|".join(map(str, (SEED, *parts))).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---- the value, as the listener should hear it


def grouped(n: str) -> str:
    """Indian grouping: 1234567 is 12,34,567."""
    head, tail = n[:-3], n[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([*parts, tail])


def shown(span: dict, text: str) -> str:
    """Made from the reference value and the line as the application wrote it, so the same for every arm."""
    kind, value = span["kind"], span["value"]
    if kind == "amount":
        rupees, _, paise = value.partition(".")
        out = "₹" + grouped(rupees) + (f".{paise}" if paise else "")
        for size, name in ((10_000_000, "crore"), (100_000, "lakh")):
            if not paise and int(rupees) >= size and int(rupees) % (size // 100) == 0:
                return f"{out} ({int(rupees) / size:g} {name})"
        return out
    if kind == "date":
        year, month, day = value.split("-")
        name = date(2000, int(month), 1).strftime("%B")
        return " ".join(([day] if day != "00" else []) + [name] + ([year] if year != "0000" else []))
    if kind == "time":
        hour, minute = map(int, value.split(":"))
        return f"{hour % 12 or 12}:{minute:02d} {'PM' if hour >= 12 else 'AM'}"
    if kind in ("phone", "code"):
        return text[span["char_start"]:span["char_end"]]  # with its spaces and dashes, easier to follow
    if kind == "quantity":  # "45" alone could be anything in the line: the next word says of what
        after = text[span["char_end"]:].split()
        return f"{value} {after[0].strip('.,;:।')}".strip() if after else value
    return value


# ---- what to ask


def load_run(run: Path) -> list[dict]:
    """The phone rows of the strict panel, with the clip and the value of each."""
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if not meta.get("strict_match"):
        raise SystemExit(f"{run}: not scored with strict matching")
    clips = {c["id"]: c for c in read_jsonl(run / "clips.jsonl") if c["channel"] == CHANNEL}
    arms = {arm for pair in CLAIMS.values() for arm in pair}
    out = []
    for r in read_jsonl(run / "rows.jsonl"):
        if r["channel"] != CHANNEL or r["condition"] not in arms or r["correct"] is None:
            continue
        if r["recogniser"] != "panel":
            raise SystemExit(f"{run}: scored by {r['recogniser']}, not by the panel")
        voice = (r["utterance_id"], r["provider"], r["model"], r["voice"])
        clip = clips["|".join((*voice, r["condition"], CHANNEL))]
        utterance = clip["utterance"]
        span = utterance["spans"][r["span_index"]]
        out.append({
            "run": run.name, "value": (run.name, *voice, r["span_index"]), "arm": r["condition"],
            "lang": r["language"].split("-")[0], "utterance": r["utterance_id"],
            "span_index": r["span_index"], "kind": span["kind"], "shown": shown(span, utterance["text"]),
            "clip_id": clip["id"], "panel_heard": int(r["correct"]),
        })
    return out


def select(rows: list[dict]) -> list[dict]:
    """The trials: rows with `sets`, what each is asked for."""
    values = defaultdict(dict)
    for r in rows:
        values[r["value"]][r["arm"]] = r
    picked, pools = defaultdict(list), defaultdict(list)
    for value in sorted(values):
        arms, differs = values[value], False
        for claim, (first, second) in CLAIMS.items():
            if first in arms and second in arms and arms[first]["panel_heard"] != arms[second]["panel_heard"]:
                differs = True
                picked[value, first].append(claim)
                picked[value, second].append(claim)
        pair = CLAIMS["B"]
        if not differs and all(arm in arms for arm in pair):
            sort = "both_heard" if arms[pair[0]]["panel_heard"] else "both_missed"
            pools[arms[pair[0]]["lang"], sort].append(value)
    for (lang, sort), pool in sorted(pools.items()):
        rng = random.Random(f"{SEED}-{lang}-{sort}")
        turn = rng.randrange(2)
        for i, value in enumerate(rng.sample(pool, min(SAMPLE, len(pool)))):
            picked[value, CLAIMS["B"][(i + turn) % 2]].append(sort)
    trials = []
    for (value, arm), sets in picked.items():
        r = values[value][arm]
        trials.append(r | {
            "sets": sets, "id": "t" + digest("trial", *value, arm)[:10],
            "clip": f"clips/{digest('clip', r['run'], r['clip_id'])[:12]}.mp3",
        })
    return trials


def order(trials: list[dict], lang: str) -> list[dict]:
    """A seeded random order. Of many shuffles, the one that best keeps clips of one line apart and lets each
    arm of a pair come first about as often as the other: a value is easier to catch the second time."""
    rng = random.Random(f"{SEED}-{lang}-order")
    trials = sorted(trials, key=lambda t: t["id"])
    best, best_cost = trials, float("inf")
    for _ in range(3000):
        rng.shuffle(trials)
        last, first, cost = {}, {}, 0.0
        for i, t in enumerate(trials):
            cost += max(0, APART - (i - last.get(t["utterance"], -APART)))
            last[t["utterance"]] = i
            first.setdefault(t["value"], t)
        for claim, (arm, _) in CLAIMS.items():
            leads = [t["arm"] == arm for t in first.values() if claim in t["sets"]]
            cost += max(0, abs(2 * sum(leads) - len(leads)) - 1)
        if cost < best_cost:
            best, best_cost = list(trials), cost
    return best


def make_sets(runs: list[Path]) -> dict[str, list[dict]]:
    if len({r.name for r in runs}) < len(runs):
        raise SystemExit("two runs have the same folder name")
    trials = select([row for run in runs for row in load_run(run)])
    return {lang: order([t for t in trials if t["lang"] == lang], lang) for lang in LANGS}


# ---- the clips


def to_mp3(source: Path, dest: Path):
    done = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source),
         "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-ac", "1", "-ar", str(RATE),
         "-c:a", "libmp3lame", "-b:a", BITRATE, str(dest)], capture_output=True)
    if done.returncode:
        raise SystemExit(f"ffmpeg failed: {done.stderr.decode(errors='replace')[-500:]}")


def make_clips(sets: dict[str, list[dict]], runs: list[Path], out: Path) -> tuple[dict[str, float], int]:
    """(seconds of each clip, how many channel copies had to be made)."""
    import soundfile as sf

    wanted = {(t["run"], t["clip_id"]): t["clip"] for ts in sets.values() for t in ts}
    shutil.rmtree(out / "clips", ignore_errors=True)
    (out / "clips").mkdir(parents=True)
    jobs, seconds, made = [], {}, 0
    memory = Path("/dev/shm")  # the WSL disk file grows with every write and never shrinks
    with tempfile.TemporaryDirectory(prefix="va-check-", dir=memory if memory.is_dir() else None) as tmp:
        for run in runs:
            ids = sorted(cid for name, cid in wanted if name == run.name)
            listed = run / "judge/manifest.jsonl"
            entries = read_jsonl(listed) if listed.exists() else []
            copies = {e["id"]: run / "judge" / e["path"] for e in entries}
            missing = [cid for cid in ids if cid not in copies or not copies[cid].exists()]
            if missing:
                from voice_ai.adapt.bench_run import clip_audio, load_clips

                clips = load_clips(run)
                for cid in missing:
                    audio, sr = clip_audio(run, clips[cid])
                    peak = float(abs(audio).max(initial=0.0))
                    copies[cid] = Path(tmp) / f"{digest(run.name, cid)[:20]}.wav"
                    # as the export does: scale a copy that passes full scale, never clip it
                    audio = audio * (0.999 / peak) if peak > 0.999 else audio
                    sf.write(copies[cid], audio, sr, subtype="PCM_16")
                made += len(missing)
            for cid in ids:
                name = wanted[run.name, cid]
                seconds[name] = sf.info(copies[cid]).duration
                jobs.append((copies[cid], out / name))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda job: to_mp3(*job), jobs))
    return seconds, made


# ---- the files


def documents(sets: dict[str, list[dict]], seconds: dict[str, float], out: Path) -> tuple[dict, dict]:
    stamp = hashlib.sha256()
    for ts in sets.values():
        for t in ts:
            stamp.update(f"{t['id']} {t['shown']} ".encode() + (out / t["clip"]).read_bytes())
    build = stamp.hexdigest()[:8]
    # Only what the page shows. Nothing here may tell one arm from another, or why a value was picked.
    manifest = {"build": build, "sets": {
        lang: {"seconds": round(sum(seconds[t["clip"]] for t in ts)),
               "trials": [{k: t[k] for k in ("id", "clip", "kind", "shown")} for t in ts]}
        for lang, ts in sets.items()}}
    fields = ("run", "arm", "lang", "utterance", "span_index", "kind", "shown", "clip", "clip_id",
              "panel_heard", "sets")
    key = {"build": build, "claims": CLAIMS, "trials": {
        t["id"]: {k: t[k] for k in fields} | {"value": "|".join(map(str, t["value"]))}
        for ts in sets.values() for t in ts}}
    return manifest, key


def build(runs: list[Path], out: Path = SITE) -> dict:
    sets = make_sets(runs)
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != SITE.resolve():
        for name in PAGE:
            shutil.copyfile(SITE / name, out / name)
    seconds, made = make_clips(sets, runs, out)
    manifest, key = documents(sets, seconds, out)
    # A script, because a page opened from disk may load scripts but not JSON.
    (out / "manifest.js").write_text(
        f"window.CHECK_MANIFEST = {json.dumps(manifest, ensure_ascii=False, indent=1)};\n", encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"build": manifest["build"], "sets": sets, "seconds": seconds, "made": made}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, action="append", required=True, help="a scored run; may be repeated")
    p.add_argument("--out", type=Path, default=SITE)
    args = p.parse_args()
    done = build(args.run, args.out)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) / 1e6
    print(f"{args.out}: build {done['build']}, {len(done['seconds'])} clips ({done['made']} channel copies "
          f"made here), {size:.1f} MB")
    for lang, ts in done["sets"].items():
        n = {name: len({t["value"] for t in ts if name in t["sets"]})
             for name in ("B", "A", "both_heard", "both_missed")}
        minutes = sum(done["seconds"][t["clip"]] for t in ts) / 60
        print(f"  {lang}: {len(ts)} trials, {minutes:.1f} min of audio. Values: {n['B']} in B, "
              f"{n['A']} in A, {n['both_heard']} both heard, {n['both_missed']} both missed")


if __name__ == "__main__":
    main()
