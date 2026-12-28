"""Statistics from the norms kernel's dump. Runs on the laptop (numpy only), no GPU.

    uv run --no-project --with numpy python kaggle/norms/analyse.py out/kaggle/va-prosody-norms data/norms
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np

MIN_SCORE = 0.5      # mean MMS_FA token probability
PAUSE_MS = 150       # silences at least this long are pauses (excluded from the rate)
VAD_SPEECH = 0.5     # Silero probability below this is non-speech
COMMA = set(",，、")
SENT = set(".?!।॥|…")

METHOD = (
    "Word-level forced alignment with torchaudio MMS_FA (20 ms frames) on uroman-romanised text; digit "
    "tokens are expanded to words first. Silence = longest non-speech run (Silero VAD, probability < 0.5, "
    "32 ms chunks) between the last letter of one word and the first letter of the next; the *_energy "
    "fields repeat this with a 10 ms energy threshold max(p95-35 dB, min(p5+10 dB, p95-15 dB)) as a "
    "cross-check. A pause is a silence >= 150 ms. Articulation rate = syllables / (speech onset to offset "
    "minus pauses), per utterance; syllables are vowel groups in the romanised text (approximate). "
    "Word-slot rate = syllables / (word onset to next word onset minus silence). Number groups = adjacent "
    "digit tokens or spelled number words (a lone 'one' is ignored). Silence before/after numbers counts "
    "only unpunctuated boundaries. Utterances with mean token probability < 0.5 or rate outside 1-12 "
    "syl/s are dropped. Common Voice speakers are capped at 100 utterances. Percentiles are over "
    "boundaries, utterances or number groups."
)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=False))


def energy_silence(db: np.ndarray) -> np.ndarray:
    hi, lo = np.percentile(db, 95), np.percentile(db, 5)
    return db < max(hi - 35, min(lo + 10, hi - 15))


def vad_silence(prob: list[int], n: int) -> np.ndarray:
    """Silero chunks resampled to the 10 ms grid."""
    p = np.asarray(prob) / 100
    centres = (np.arange(n) * 0.01) / 0.032
    return p[np.minimum(centres.astype(int), len(p) - 1)] < VAD_SPEECH


def boundary_class(a: dict, b: dict) -> str:
    p = set(a["after"])
    if p & COMMA:
        return "comma"
    if p & SENT:
        return "sentence"
    return "other" if p or b["before"] else "none"


def boundary_silences(toks: list[dict], silent: np.ndarray) -> list[int]:
    out = []
    for a, b in zip(toks, toks[1:], strict=False):
        lo, hi = max(0, int(a["last_start"] * 100)), int(b["first_end"] * 100) + 1
        out.append(max(((e - s) * 10 for s, e in runs(silent[lo:hi])), default=0))
    return out


def dist(values: list, digits: int = 0) -> dict:
    if not values:
        return {"n": 0}
    q = np.percentile(values, [10, 25, 50, 75, 90])
    keys = ("p10", "p25", "median", "p75", "p90")
    return {"n": len(values), **{k: round(float(v), digits) for k, v in zip(keys, q, strict=False)}}


def pause_stats(values: list) -> dict:
    paused = [v for v in values if v >= PAUSE_MS]
    return {"all_ms": dist(values), "share_paused": round(len(paused) / len(values), 3) if values else None,
            "when_paused_ms": dist(paused)}


class Lang:
    def __init__(self) -> None:
        classes = ("comma", "sentence", "none", "other")
        self.gaps = {c: [] for c in classes}
        self.egaps = {c: [] for c in classes}
        self.rates, self.erates, self.scores, self.slots = [], [], [], []
        self.spk_rate, self.spk_comma = {}, {}
        self.num = {k: {"rate": [], "neighbour_rate": [], "ratio": [], "silence_before": [],
                        "silence_after": []}
                    for k in ("words", "digits")}
        self.low_score = self.implausible = self.used = 0
        self.seconds = 0.0


def phonation(silent: np.ndarray) -> tuple[float, float, float] | None:
    voiced = [r for r in runs(~silent) if r[1] - r[0] >= 3]
    if not voiced:
        return None
    onset, offset = voiced[0][0] / 100, voiced[-1][1] / 100
    inner = sum((b - a) / 100 for a, b in runs(silent)
                if a / 100 > onset and b / 100 < offset and (b - a) * 10 >= PAUSE_MS)
    return onset, offset, offset - onset - inner


def process(row: dict, s: Lang, nums: set, amb: set, out_rows: list) -> None:
    lang, u, spk, toks = row["lang"], row["u"], row["spk"], row["tokens"]
    real = [t for t in toks if t["rom"]]
    n_letters = sum(len(t["rom"]) for t in real)
    score = sum(t["score"] * len(t["rom"]) for t in real) / max(n_letters, 1)
    s.scores.append(score)
    if score < MIN_SCORE:
        s.low_score += 1
        return
    db = np.asarray(row["db"], dtype=float)
    silent = vad_silence(row["vad"], len(db))
    ph, eph = phonation(silent), phonation(energy_silence(db))
    total_syl = sum(t["syl"] for t in toks)
    rate = total_syl / ph[2] if ph and ph[2] > 0.2 else 0
    if not 1.0 <= rate <= 12.0 or len(real) != len(toks):
        s.implausible += 1
        return
    offset = ph[1]
    sil = boundary_silences(toks, silent)
    esil = boundary_silences(toks, energy_silence(db))
    s.used += 1
    s.seconds += row["sec"]
    s.rates.append(rate)
    if eph and eph[2] > 0.2:
        s.erates.append(total_syl / eph[2])
    if spk >= 0:
        s.spk_rate.setdefault(spk, []).append(rate)
    for i, ms in enumerate(sil):
        cls = boundary_class(toks[i], toks[i + 1])
        s.gaps[cls].append(ms)
        s.egaps[cls].append(esil[i])
        if spk >= 0 and cls == "comma":
            s.spk_comma.setdefault(spk, []).append(ms)
        gap = max(0.0, toks[i + 1]["start"] - toks[i]["end"]) * 1000
        out_rows.append([lang, u, spk, "gap", cls, ms, esil[i], round(gap), "", "", "", round(score, 3)])

    dur = []
    for i, t in enumerate(toks):
        end = toks[i + 1]["start"] - sil[i] / 1000 if i + 1 < len(toks) else max(offset, t["end"])
        dur.append(max(end - t["start"], 0.02 * len(t["rom"])))

    def plain(k: int) -> str:
        return unicodedata.normalize("NFC", toks[k]["w"].lower())

    flag = [t["digit"] or plain(k) in nums or plain(k) in amb for k, t in enumerate(toks)]
    grouped: set[int] = set()
    i = 0
    while i < len(toks):
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(toks) and flag[j + 1] and boundary_class(toks[j], toks[j + 1]) == "none":
            j += 1
        g = range(i, j + 1)
        i = j + 1
        if all(plain(k) in amb for k in g):
            continue
        grouped.update(g)
        kind = "digits" if any(toks[k]["digit"] for k in g) else "words"
        ns = s.num[kind]
        gsyl, gdur = sum(toks[k]["syl"] for k in g), sum(dur[k] for k in g)
        ns["rate"].append(gsyl / gdur)
        nb = [k for k in (g[0] - 1, g[-1] + 1) if 0 <= k < len(toks) and not flag[k]]
        if nb:
            nr = sum(toks[k]["syl"] for k in nb) / sum(dur[k] for k in nb)
            ns["neighbour_rate"].append(nr)
            ns["ratio"].append(gsyl / gdur / nr)
        before = after = ""
        if g[0] > 0 and boundary_class(toks[g[0] - 1], toks[g[0]]) == "none":
            before = sil[g[0] - 1]
            ns["silence_before"].append(before)
        if g[-1] + 1 < len(toks) and boundary_class(toks[g[-1]], toks[g[-1] + 1]) == "none":
            after = sil[g[-1]]
            ns["silence_after"].append(after)
        out_rows.append([lang, u, spk, "number_" + kind, f"before={before};after={after}", "", "", "",
                         gsyl, round(gdur * 1000), round(gsyl / gdur, 3), round(score, 3)])
    s.slots += [toks[k]["syl"] / dur[k] for k in range(len(toks)) if k not in grouped]


def main(raw: Path, out: Path) -> None:
    info = json.loads((raw / "info.json").read_text(encoding="utf-8"))
    nfc = lambda ws: {unicodedata.normalize("NFC", w) for w in ws}  # noqa: E731
    stats = {lang: Lang() for lang in info}
    sets = {lang: (nfc(i["number_words"]), nfc(i["ambiguous_number_words"])) for lang, i in info.items()}
    rows: list = []
    with gzip.open(raw / "aligned.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            process(row, stats[row["lang"]], *sets[row["lang"]], rows)

    summary = {}
    for lang, s in stats.items():
        i = info[lang]
        summary[lang] = {
            "corpus": i["corpus"], "utterances_used": s.used,
            "utterances_available": i["utterances_available"],
            "audio_hours": round(s.seconds / 3600, 2),
            "dropped": {**i["dropped"], "low_score": s.low_score, "implausible_rate": s.implausible},
            "alignment_score": dist(s.scores, 3),
            "pause_after_comma": pause_stats(s.gaps["comma"]),
            "pause_after_sentence_end_inside_clip": pause_stats(s.gaps["sentence"]),
            "pause_at_unpunctuated_boundary": pause_stats(s.gaps["none"]),
            "pause_after_other_punctuation": pause_stats(s.gaps["other"]),
            "pause_after_comma_energy": pause_stats(s.egaps["comma"]),
            "pause_after_sentence_end_inside_clip_energy": pause_stats(s.egaps["sentence"]),
            "pause_at_unpunctuated_boundary_energy": pause_stats(s.egaps["none"]),
            "articulation_rate_syl_per_s": dist(s.rates, 2),
            "articulation_rate_syl_per_s_energy": dist(s.erates, 2),
            "word_slot_rate_non_number_syl_per_s": dist(s.slots, 2),
            "numbers": {k: {"groups": len(n["rate"]), "rate_syl_per_s": dist(n["rate"], 2),
                            "neighbour_rate_syl_per_s": dist(n["neighbour_rate"], 2),
                            "rate_ratio_to_neighbours": dist(n["ratio"], 2),
                            "silence_before_ms": pause_stats(n["silence_before"]),
                            "silence_after_ms": pause_stats(n["silence_after"])} for k, n in s.num.items()},
        }
        if s.spk_rate:
            summary[lang]["speaker_balanced"] = {
                "speakers": len(s.spk_rate),
                "rate_median_of_speaker_medians":
                    round(float(np.median([np.median(v) for v in s.spk_rate.values()])), 2),
                "speakers_with_commas": len(s.spk_comma),
                "comma_pause_median_of_speaker_medians_ms":
                    round(float(np.median([np.median(v) for v in s.spk_comma.values()]))),
            }
    out.mkdir(parents=True, exist_ok=True)
    (out / "human_norms.json").write_text(
        json.dumps({"method": METHOD, "languages": summary}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")

    random.seed(7)
    random.shuffle(rows)
    keep, seen = [], {}
    for r in rows:
        if r[3] == "gap" and r[4] in ("none", "other"):
            seen[(r[0], r[4])] = seen.get((r[0], r[4]), 0) + 1
            if seen[(r[0], r[4])] > 2000:
                continue
        keep.append(r)
    keep.sort(key=lambda r: (r[0], r[1]))
    with (out / "human_norms.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["language", "utterance", "speaker", "kind", "boundary", "silence_ms", "silence_energy_ms",
                    "aligner_gap_ms", "syllables", "duration_ms", "rate_syl_per_s", "alignment_score"])
        w.writerows(keep)

    for lang, v in summary.items():
        line = f"{lang} used={v['utterances_used']} {v['audio_hours']}h"
        for key, name in (("pause_after_comma", "comma"), ("pause_after_sentence_end_inside_clip", "sent"),
                          ("pause_at_unpunctuated_boundary", "none")):
            for suffix, tag in (("", ""), ("_energy", "(energy)")):
                p = v[key + suffix]
                line += (f"\n  {name}{tag}: n={p['all_ms']['n']} median={p['all_ms'].get('median')} "
                         f"p75={p['all_ms'].get('p75')} share={p['share_paused']} "
                         f"paused_median={p['when_paused_ms'].get('median')}")
        line += (f"\n  rate={v['articulation_rate_syl_per_s']}"
                 f"\n  rate(energy)={v['articulation_rate_syl_per_s_energy']}")
        for k, n in v["numbers"].items():
            line += (f"\n  num {k}: {n['groups']} rate={n['rate_syl_per_s'].get('median')} "
                     f"ratio={n['rate_ratio_to_neighbours'].get('median')} "
                     f"before_share={n['silence_before_ms']['share_paused']} "
                     f"after_share={n['silence_after_ms']['share_paused']}")
        line += f"\n  dropped={v['dropped']} {v.get('speaker_balanced', '')}"
        print(line)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
