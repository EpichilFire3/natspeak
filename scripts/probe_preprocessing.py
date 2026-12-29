"""Does Sarvam's `enable_preprocessing` fix the misreadings? Same texts as before, with the switch on.

    KIT_CACHE_MODE=record uv run python scripts/probe_preprocessing.py plan|pilot|run
    uv run python scripts/probe_preprocessing.py csv      # free: rebuild data/probe/preprocessing.csv

"Off" is what was already recorded: the probe's readings (data/probe/readings.csv, audio from the cache) and
the pilot's default lines that showed a misreading (out/pilot/verbatim.json). Verdicts were assigned by hand
from the transcripts with the probe's rule (correct / odd / wrong; "unclear" where the transcript cannot
settle it): see ON_DIFFERS and LINE_FAULTS below.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import soundfile as sf

from natspeak.analysis.probe import StudyGuard, load_plan, study_calls
from natspeak.cache.store import CacheStore, cached_synth
from natspeak.contracts import SynthRequest
from natspeak.cost.guard import CostGuard
from natspeak.providers.registry import get_provider
from natspeak.stt import get_transcriber

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/probe"
LEDGER = ROOT / "out/preprocessing_ledger.jsonl"
CAPS = {"sarvam": 10.0, "sarvam_stt": 5.0}
# A third of the v4-flash readings: the kinds that went wrong, plus one amount.
FLASH = {"time0", "time1", "code0", "amount0"}
PILOT_LINES = ["hi-b03", "hi-b20", "hi-b12", "mr-b03", "gu-b16", "en-b17", "en-b03",  # paise
               "mr-b07", "gu-b06", "hi-b13", "gu-b13", "hi-b15", "gu-b11", "hi-b18",  # time word
               "mr-b11", "mr-b16", "mr-b23",
               "gu-b03", "gu-b01"]  # the date with ના, the decimal lakh
# Readings judged differently with the switch on. Every other one keeps its "off" verdict.
ON_DIFFERS = {
    ("gu-code0", "bulbul:v4-flash"): ("unclear", "heard 'seven D nine' as 'seventy nine' / KB479 in three "
                                      "modes: the D may be lost, or the recogniser merged 'seven D'"),
    ("en-code1", "bulbul:v3"): ("unclear", "heard PM for PN in three modes: M and N sound alike"),
    ("hi-amount1", "bulbul:v3"): ("correct", "the closing word of the carrier, not the value, was not heard"),
}
# Pilot lines: the fault looked at, off and on. "ok" means the fault is not there.
PAISE, DOUBLED = "paise read as decimals", "clock word doubled"
LINE_FAULTS = {
    **dict.fromkeys(PILOT_LINES[1:7], PAISE),
    **dict.fromkeys(PILOT_LINES[7:17], DOUBLED),
    "hi-b03": f"{PAISE}; {DOUBLED}",
    "hi-b13": "clock word not doubled; house number 42 read as digits",
    "gu-b03": "date 09/10/2027 read as 'zero nine by ten by'",
    "gu-b01": "2.35 lakh read 'two point three five'",
}
PILOT_TRY = ["reading hi time0 bulbul:v3", "reading hi code0 bulbul:v3", "line hi-b03"]


def items() -> list[dict]:
    """Every item: the request with the switch on, and where the "off" transcript comes from."""
    out = []
    study = load_plan(ROOT / "config/probe_plan.yaml").study
    for v in [v for v in study.vendors if v.provider == "sarvam"]:
        for c in [c for c in study_calls(study, v) if c.section == "value"]:
            short = c.item.split("-", 1)[1]
            if v.model == "bulbul:v4-flash" and short not in FLASH:
                continue
            out.append({"name": f"reading {c.item[:2]} {short} {v.model}", "set": "reading", "item": c.item,
                        "kind": c.variant, "written": c.value, "off": c.request})
    lines = {(d["utterance"]): d for d in json.loads((ROOT / "out/pilot/verbatim.json").read_text("utf-8"))
             if d["vendor"] == "sarvam" and d["condition"] == "default"}
    for u in PILOT_LINES:
        d = lines[u]
        request = SynthRequest(provider="sarvam", model="bulbul:v3", voice="shubh", text=d["sent"],
                               language=f"{u[:2]}-IN", params={})
        out.append({"name": f"line {u}", "set": "line", "item": u, "kind": "line", "written": "",
                    "off": request, "heard_off": d["heard"]})
    for x in out:
        x["on"] = x["off"].model_copy(update={"params": {"enable_preprocessing": True}})
    return out


def pilot_clip(request: SynthRequest) -> Path:
    """The pilot's own cached clip for a line (scripts/pilot_headroom.py names it by its body)."""
    body = {"text": request.text, "language_code": request.language, "model": "bulbul:v3", "speaker": "shubh",
            "speech_sample_rate": 24000, "output_audio_codec": "wav"}
    key = json.dumps(["https://api.sarvam.ai/text-to-speech", body], sort_keys=True, ensure_ascii=False)
    return ROOT / f"out/pilot/cache/tts_{hashlib.sha256(key.encode()).hexdigest()[:24]}.wav"


def one(x: dict, provider, store, guard, stt) -> dict:
    on = cached_synth(provider, x["on"], store, guard=guard)
    if on.status.value != "ok":
        raise SystemExit(f"{x['name']}: {on.status.value} {on.error_code} {on.error_detail}")
    row = {"set": x["set"], "item": x["item"], "model": x["on"].model, "language": x["on"].language,
           "kind": x["kind"], "written": x["written"], "text": x["on"].text,
           "heard_on": stt.transcribe(on.audio_path, x["on"].language).text,
           "duration_on_s": round(sf.info(str(on.audio_path)).duration, 2),
           "latency_on_ms": round(on.latency_ms)}
    if x["set"] == "reading":
        off = cached_synth(provider, x["off"], CacheStore(store.root, "replay"))
        replay = get_transcriber("sarvam", store=CacheStore(store.root, "replay"))
        row["heard_off"] = replay.transcribe(off.audio_path, x["off"].language).text
        row["duration_off_s"] = round(sf.info(str(off.audio_path)).duration, 2)
        row["latency_off_ms"] = round(off.latency_ms)
    else:
        row["heard_off"] = x["heard_off"]
        clip = pilot_clip(x["off"])
        row["duration_off_s"] = round(sf.info(str(clip)).duration, 2) if clip.exists() else ""
        row["latency_off_ms"] = ""
    return row


def main(mode: str) -> None:
    every = items()
    provider = get_provider("sarvam")
    if mode == "plan":
        chars = {m: sum(len(x["on"].text) for x in every if x["on"].model == m) for m in provider.models}
        cost = sum(provider.estimate_cost(x["on"]) for x in every)
        print(len(every), "items", chars, f"INR {cost:.2f}")
        return
    if mode == "pilot":
        every = [x for x in every if x["name"] in PILOT_TRY]
    store = CacheStore(mode="replay") if mode == "csv" else CacheStore()
    LEDGER.parent.mkdir(exist_ok=True)
    guard = StudyGuard(LEDGER, CostGuard.from_settings(), CAPS, {})
    stt = get_transcriber("sarvam", store=store, guard=guard)
    rows = [one(x, provider, store, guard, stt) for x in every]
    if mode == "pilot":
        print(json.dumps(rows, ensure_ascii=False, indent=1))
    else:
        with (DATA / "readings.csv").open(encoding="utf-8") as f:
            probe = {(r["language"], r["model"], r["written"]): r["verdict"]
                     for r in csv.DictReader(f) if r["provider"] == "sarvam"}
        fields = ["set", "item", "model", "language", "kind", "written", "text", "heard_off", "heard_on",
                  "verdict_off", "verdict_on", "note", "duration_off_s", "duration_on_s",
                  "latency_off_ms", "latency_on_ms"]
        with (DATA / "preprocessing.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fields, restval="", lineterminator="\n")
            w.writeheader()
            for r in rows:
                if r["set"] == "reading":
                    off = probe[r["language"], r["model"], r["written"]]
                    on, note = ON_DIFFERS.get((r["item"], r["model"]), (off, ""))
                else:
                    off = on = LINE_FAULTS[r["item"]]
                    note = ""
                w.writerow(r | {"verdict_off": off, "verdict_on": on, "note": note})
        for r in rows:
            print(f"## {r['item']} {r['model']} {r['kind']} {r['written']}")
            print("  off:", r["heard_off"])
            print("  on: ", r["heard_on"])
    spent = guard.spent()
    print({k: (c, round(inr, 2)) for k, (c, inr) in spent.items()}, "total",
          round(math.fsum(i for _, i in spent.values()), 2))


if __name__ == "__main__":
    main(sys.argv[1])
