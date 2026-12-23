"""Measure human read-speech pauses and articulation rate with MMS_FA word alignment."""
import csv
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uroman"], check=True)

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
import uroman
from huggingface_hub import hf_hub_download

# __INCLUDE__ src/voice_ai/text/spoken.py as SPOKEN_SRC
spoken = {"__name__": "spoken"}
exec(SPOKEN_SRC, spoken)

T0 = time.time()
random.seed(7)
OUT = "/kaggle/working"
LIMIT_S = {"en-IN": 14 * 60}      # alignment time cap per language
DEFAULT_LIMIT_S = 12 * 60
MIN_SCORE = 0.5                   # mean MMS_FA token probability
PAUSE_MS = 150                    # silences at least this long are "pauses" (excluded from rate)
SPEAKER_CAP = 100                 # utterances per Common Voice speaker
CV_FILES = 3
SR = 16000
LANGS = {"hi-IN": ("hi_in", "hin"), "mr-IN": ("mr_in", "mar"), "gu-IN": ("gu_in", "guj"), "en-IN": (None, "eng")}

dev = torch.device("cuda")
bundle = torchaudio.pipelines.MMS_FA
model = bundle.get_model(with_star=True).to(dev).eval()
DICT = bundle.get_dict(star="*")
UR = uroman.Uroman()
print("model ready", round(time.time() - T0), "s", flush=True)

COMMA = set(",，、")
SENT = set(".?!।॥|…")
DIGIT = re.compile(r"[0-9०-९૦-૯]")


def is_punct(c):
    return unicodedata.category(c)[0] in "PS" or c == "|"


def tokenise(text):
    """-> [{'w': word, 'after': punctuation that follows, 'before': punctuation that leads}]"""
    out = []
    pending = ""
    for tok in text.split():
        i, j = 0, len(tok)
        while i < j and is_punct(tok[i]):
            i += 1
        while j > i and is_punct(tok[j - 1]) and tok[j - 1] not in "%$₹°":
            j -= 1
        core = tok[i:j]
        if not core:
            if out:
                out[-1]["after"] += tok
            else:
                pending += tok
            continue
        out.append({"w": core, "before": pending + tok[:i], "after": tok[j:]})
        pending = ""
    return out


def boundary_class(a, b):
    p = set(a["after"])
    if p & COMMA:
        return "comma"
    if p & SENT:
        return "sentence"
    if p or b["before"]:
        return "other"
    return "none"


def verbalise(word, lang):
    """Spoken form of a token holding digits, or None."""
    plain = "".join(str(unicodedata.digit(c)) if DIGIT.match(c) else c for c in word)
    parts = re.findall(r"\d[\d,]*(?:\.\d+)?|[^\d]+", plain)
    said = []
    try:
        for p in parts:
            if p[0].isdigit():
                p = p.replace(",", "")
                if "." in p:
                    said.append(spoken["number"](p, lang))
                else:
                    n = int(p)
                    said.append(spoken["cardinal"](n, lang, year=len(p) == 4 and 1100 <= n <= 2099))
            elif p.strip("-–:/"):
                said.append(p.strip("-–:/"))
    except Exception:  # noqa: BLE001
        return None
    return " ".join(said) or None


def romanise(text, lcode):
    r = UR.romanize_string(unicodedata.normalize("NFC", text), lcode=lcode).lower()
    return "".join(c for c in r if c in DICT and c not in "-*")


def syllables(rom, lcode):
    groups = len(re.findall(r"[aeiou]+" if lcode != "eng" else r"[aeiouy]+", rom))
    if lcode == "eng" and groups > 1 and re.search(r"[^aeiouyl]e$", rom):
        groups -= 1
    return max(groups, 1)


def number_words(lang):
    words, ambiguous = set(), set()
    for n in list(range(100)) + [100, 1000, 100000, 10000000, 1000000]:
        words.update(spoken["cardinal"](n, lang).replace("-", " ").lower().split())
    for n in (1,):
        ambiguous.update(spoken["cardinal"](n, lang).lower().split())
    words.discard("and")
    return words - ambiguous, ambiguous


def silence_track(x):
    hop, win = SR // 100, SR // 50
    pad = np.pad(x, (win // 2, win))
    n = len(x) // hop + 1
    db = np.array([10 * np.log10(np.mean(pad[i * hop: i * hop + win] ** 2) + 1e-10) for i in range(n)])
    hi, lo = np.percentile(db, 95), np.percentile(db, 5)
    thr = max(hi - 35, min(lo + 8, hi - 22))
    return db < thr, hi - lo


def runs(mask):
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(edges[::2], edges[1::2]))


@torch.inference_mode()
def align(x, words_tokens):
    wave = torch.from_numpy(x).to(dev).unsqueeze(0)
    emission, _ = model(wave)
    flat = [DICT[c] for w in words_tokens for c in w]
    if len(flat) >= emission.shape[1]:
        return None
    targets = torch.tensor([flat], dtype=torch.int32, device=dev)
    ali, scores = torchaudio.functional.forced_align(emission, targets, blank=0)
    spans = torchaudio.functional.merge_tokens(ali[0], scores[0].exp())
    if len(spans) != len(flat):
        return None
    sec = len(x) / emission.shape[1] / SR
    out, i = [], 0
    for w in words_tokens:
        s = spans[i:i + len(w)]
        i += len(w)
        out.append({"start": s[0].start * sec, "end": s[-1].end * sec, "last_start": s[-1].start * sec,
                    "first_end": s[0].end * sec, "score": sum(t.score for t in s) / len(s), "n": len(w)})
    return out


def fleurs(cfg):
    for split in ("train", "dev"):
        tsv = hf_hub_download("google/fleurs", f"data/{cfg}/{split}.tsv", repo_type="dataset", local_dir="/tmp/fl")
        tar = hf_hub_download("google/fleurs", f"data/{cfg}/audio/{split}.tar.gz", repo_type="dataset", local_dir="/tmp/fl")
        root = f"/tmp/fl/x/{cfg}"
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
        os.remove(tar)
        with open(tsv, encoding="utf-8") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                path = f"{root}/{split}/{f[1]}"
                if os.path.exists(path):
                    yield {"id": f"{split}/{f[1]}", "text": f[2], "path": path, "speaker": None, "split": split}


def common_voice_india():
    for i in range(CV_FILES):
        p = hf_hub_download("WillHeld/india_accent_cv", f"data/train-{i:05d}-of-00034.parquet",
                            repo_type="dataset", local_dir="/tmp/cv")
        t = pq.read_table(p, columns=["client_id", "sentence", "accents", "up_votes", "down_votes", "audio"])
        for r in t.to_pylist():
            if "India" in (r["accents"] or "") and int(r["up_votes"] or 0) > int(r["down_votes"] or 0):
                yield {"id": r["audio"]["path"], "text": r["sentence"], "bytes": r["audio"]["bytes"],
                       "speaker": r["client_id"], "split": "train"}
        os.remove(p)


def load(item):
    x, sr = sf.read(item.get("path") or io.BytesIO(item["bytes"]), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x).to(dev), sr, SR).cpu().numpy()
    return x


def dist(values, digits=0):
    if not values:
        return {"n": 0}
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return {"n": len(values), **{k: round(float(v), digits) for k, v in zip(("p10", "p25", "median", "p75", "p90"), q)}}


def pause_stats(values):
    paused = [v for v in values if v >= PAUSE_MS]
    return {"all_ms": dist(values), "share_paused": round(len(paused) / len(values), 3) if values else None,
            "when_paused_ms": dist(paused)}


summary, rows, utt_rows = {}, [], []
os.makedirs(f"{OUT}/judge_proof", exist_ok=True)
proof = []

for lang, (cfg, lcode) in LANGS.items():
    t_dl = time.time()
    items = list(fleurs(cfg) if cfg else common_voice_india())
    print(lang, "items", len(items), "download", round(time.time() - t_dl), "s", flush=True)
    if cfg:
        take = {"hi-IN": 4, "mr-IN": 3, "gu-IN": 3}[lang]
        for k, it in enumerate(sorted((i for i in items if i["split"] == "dev"), key=lambda i: i["id"])[:take]):
            name = f"{lang[:2]}-{k}.wav"
            sf.write(f"{OUT}/judge_proof/{name}", load(it), SR, subtype="PCM_16")
            proof.append({"id": name[:-4], "path": name, "language": lang, "text": it["text"]})
    random.shuffle(items)
    nums, amb = number_words(lang)
    speakers, used = {}, {}
    gaps = {"comma": [], "sentence": [], "none": [], "other": []}
    spk_rate, spk_comma = {}, {}
    rates, scores, audio_s = [], [], 0.0
    numstat = {k: {"rate": [], "neighbour_rate": [], "ratio": [], "silence_before": [], "silence_after": []}
               for k in ("words", "digits")}
    other_slot_rates, plain_next_to_number = [], 0
    drop = {"low_score": 0, "align_failed": 0, "speaker_cap": 0, "implausible_rate": 0, "error": 0}
    n_ok = 0
    start = time.time()
    for u, it in enumerate(items):
        if time.time() - start > LIMIT_S.get(lang, DEFAULT_LIMIT_S):
            break
        spk = speakers.setdefault(it["speaker"], len(speakers)) if it["speaker"] else -1
        if spk >= 0 and used.get(spk, 0) >= SPEAKER_CAP:
            drop["speaker_cap"] += 1
            continue
        try:
            toks = tokenise(it["text"])
            if not toks:
                continue
            for t in toks:
                t["digit"] = bool(DIGIT.search(t["w"]))
                said = verbalise(t["w"], lang) if t["digit"] else t["w"]
                said_rom = [romanise(p, lcode) for p in (said or "").split()]
                t["rom"] = "".join(said_rom)
                t["syl"] = sum(syllables(r, lcode) for r in said_rom if r) if t["rom"] else 0
            x = load(it)
            al = align(x, [t["rom"] or "*" for t in toks])
            if al is None:
                drop["align_failed"] += 1
                continue
            real = [a for a, t in zip(al, toks) if t["rom"]]
            score = sum(a["score"] * a["n"] for a in real) / max(sum(a["n"] for a in real), 1)
            scores.append(score)
            if score < MIN_SCORE:
                drop["low_score"] += 1
                continue
            silent, snr = silence_track(x)
            sr_runs = runs(silent)
            voiced = [r for r in runs(~silent) if r[1] - r[0] >= 3]
            if not voiced:
                drop["error"] += 1
                continue
            onset, offset = voiced[0][0] / 100, voiced[-1][1] / 100
            inner = sum((b - a) / 100 for a, b in sr_runs
                        if a / 100 > onset and b / 100 < offset and (b - a) * 10 >= PAUSE_MS)
            phon = offset - onset - inner
            total_syl = sum(t["syl"] for t in toks)
            rate = total_syl / phon if phon > 0.2 else 0
            if not 1.0 <= rate <= 12.0 or any(not t["rom"] for t in toks):
                drop["implausible_rate"] += 1
                continue

            sil = []   # silence in ms at the boundary after word i
            for i in range(len(toks) - 1):
                a = max(0, int(al[i]["last_start"] * 100))
                b = int(al[i + 1]["first_end"] * 100) + 1
                sil.append(max((int(e - s) * 10 for s, e in runs(silent[a:b])), default=0))

            n_ok += 1
            used[spk] = used.get(spk, 0) + 1
            audio_s += len(x) / SR
            rates.append(rate)
            if spk >= 0:
                spk_rate.setdefault(spk, []).append(rate)
            utt_rows.append([lang, u, spk, len(toks), total_syl, round(len(x) / SR, 2), round(rate, 3),
                             round(score, 3), round(float(snr), 1)])
            for i, ms in enumerate(sil):
                cls = boundary_class(toks[i], toks[i + 1])
                gaps[cls].append(ms)
                if spk >= 0 and cls == "comma":
                    spk_comma.setdefault(spk, []).append(ms)
                gap = max(0.0, al[i + 1]["start"] - al[i]["end"]) * 1000
                rows.append([lang, u, spk, "gap", cls, ms, round(gap), "", "", "", round(score, 3)])

            dur = []   # word slot: onset to next onset, minus the silence between
            for i, t in enumerate(toks):
                end = al[i + 1]["start"] - sil[i] / 1000 if i + 1 < len(toks) else max(offset, al[i]["end"])
                dur.append(max(end - al[i]["start"], 0.02 * len(t["rom"])))
            flag = [t["digit"] or t["rom"] and (t["w"].lower() in nums or t["w"].lower() in amb) for t in toks]
            i = 0
            grouped = set()
            while i < len(toks):
                if not flag[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(toks) and flag[j + 1] and boundary_class(toks[j], toks[j + 1]) == "none":
                    j += 1
                g = range(i, j + 1)
                i = j + 1
                if all(toks[k]["w"].lower() in amb for k in g):
                    continue
                grouped.update(g)
                kind = "digits" if any(toks[k]["digit"] for k in g) else "words"
                s = numstat[kind]
                gsyl, gdur = sum(toks[k]["syl"] for k in g), sum(dur[k] for k in g)
                s["rate"].append(gsyl / gdur)
                nb = [k for k in (g[0] - 1, g[-1] + 1) if 0 <= k < len(toks) and not flag[k]]
                if nb:
                    nr = sum(toks[k]["syl"] for k in nb) / sum(dur[k] for k in nb)
                    s["neighbour_rate"].append(nr)
                    s["ratio"].append(gsyl / gdur / nr)
                before = after = ""
                if g[0] > 0 and boundary_class(toks[g[0] - 1], toks[g[0]]) == "none":
                    before = sil[g[0] - 1]
                    s["silence_before"].append(before)
                if g[-1] + 1 < len(toks) and boundary_class(toks[g[-1]], toks[g[-1] + 1]) == "none":
                    after = sil[g[-1]]
                    s["silence_after"].append(after)
                rows.append([lang, u, spk, "number_" + kind, f"before={before};after={after}", "", "",
                             gsyl, round(gdur * 1000), round(gsyl / gdur, 3), round(score, 3)])
            other_slot_rates += [toks[k]["syl"] / dur[k] for k in range(len(toks)) if k not in grouped]
        except Exception as e:  # noqa: BLE001
            drop["error"] += 1
            if drop["error"] <= 5:
                print("ERR", lang, it["id"], repr(e), flush=True)
        if n_ok == 20 and u < 40:
            print("sample", [(t["w"], t["rom"], t["syl"]) for t in toks][:14], flush=True)

    summary[lang] = {
        "corpus": "FLEURS " + cfg + " train+dev" if cfg else "Common Voice English, accent 'India and South Asia'",
        "utterances_used": n_ok, "utterances_available": len(items),
        "audio_hours": round(audio_s / 3600, 2), "dropped": drop,
        "alignment_score": dist(scores, 3),
        "pause_after_comma": pause_stats(gaps["comma"]),
        "pause_after_sentence_end_inside_clip": pause_stats(gaps["sentence"]),
        "pause_at_unpunctuated_boundary": pause_stats(gaps["none"]),
        "pause_after_other_punctuation": pause_stats(gaps["other"]),
        "articulation_rate_syl_per_s": dist(rates, 2),
        "word_slot_rate_non_number_syl_per_s": dist(other_slot_rates, 2),
        "numbers": {k: {"groups": len(s["rate"]), "rate_syl_per_s": dist(s["rate"], 2),
                        "neighbour_rate_syl_per_s": dist(s["neighbour_rate"], 2),
                        "rate_ratio_to_neighbours": dist(s["ratio"], 2),
                        "silence_before_ms": pause_stats(s["silence_before"]),
                        "silence_after_ms": pause_stats(s["silence_after"])} for k, s in numstat.items()},
    }
    if spk_rate:
        summary[lang]["speaker_balanced"] = {
            "speakers": len(spk_rate),
            "rate_median_of_speaker_medians": round(float(np.median([np.median(v) for v in spk_rate.values()])), 2),
            "comma_pause_median_of_speaker_medians_ms": round(float(np.median([np.median(v) for v in spk_comma.values()]))),
            "speakers_with_commas": len(spk_comma),
        }
    s = summary[lang]
    print(lang, "used", n_ok, "hours", s["audio_hours"], "dropped", drop, "score", s["alignment_score"],
          "\n  comma", s["pause_after_comma"], "\n  sentence", s["pause_after_sentence_end_inside_clip"],
          "\n  none", s["pause_at_unpunctuated_boundary"], "\n  rate", s["articulation_rate_syl_per_s"],
          "\n  elapsed", round(time.time() - T0), flush=True)

    json.dump({"method": METHOD if "METHOD" in globals() else None, "languages": summary},
              open(f"{OUT}/human_norms.json", "w"), indent=1, ensure_ascii=False)

method = (
    "Word-level forced alignment with torchaudio MMS_FA (20 ms frames) on uroman-romanised text; digit tokens are "
    "expanded to words first. Silence = longest run of 10 ms frames below an utterance-relative energy threshold "
    "max(p95-35 dB, min(p5+8 dB, p95-22 dB)) between the last letter of one word and the first letter of the next; "
    f"a pause is a silence >= {PAUSE_MS} ms. Articulation rate = syllables / (speech onset to offset minus pauses), "
    "per utterance; syllables are vowel groups in the romanised text (approximate). Word-slot rate = syllables / "
    "(word onset to next word onset minus silence). Number groups = adjacent digit tokens or spelled number words "
    "(a lone 'one' is ignored). Silence before/after numbers counts only unpunctuated boundaries. Utterances with mean "
    f"token probability < {MIN_SCORE} or rate outside 1-12 syl/s are dropped. Common Voice speakers are capped at "
    f"{SPEAKER_CAP} utterances. Percentiles are over boundaries, utterances or number groups."
)
json.dump({"method": method, "languages": summary}, open(f"{OUT}/human_norms.json", "w"), indent=1, ensure_ascii=False)

keep, seen = [], {}
random.shuffle(rows)
for r in rows:
    if r[3] == "gap" and r[4] in ("none", "other"):
        seen[(r[0], r[4])] = seen.get((r[0], r[4]), 0) + 1
        if seen[(r[0], r[4])] > 2500:
            continue
    keep.append(r)
keep.sort(key=lambda r: (r[0], r[1]))
with open(f"{OUT}/human_norms.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["language", "utterance", "speaker", "kind", "boundary", "silence_ms", "aligner_gap_ms",
                "syllables", "duration_ms", "rate_syl_per_s", "alignment_score"])
    w.writerows(keep)
with open(f"{OUT}/utterances.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["language", "utterance", "speaker", "words", "syllables", "seconds", "rate", "score", "snr_db"])
    w.writerows(utt_rows)
with open(f"{OUT}/judge_proof/manifest.jsonl", "w", encoding="utf-8") as fh:
    fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in proof)
print("DONE total", round(time.time() - T0), "s", flush=True)
