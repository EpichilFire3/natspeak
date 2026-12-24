"""How the vendors' current models read values: eleven_v4, bulbul:v4-flash and Gemini speech.

    uv run --no-sync python scripts/probe_readings_more.py plan
    KIT_CACHE_MODE=record uv run --no-sync python scripts/probe_readings_more.py pilot|default|rewrite MODEL
    uv run --no-sync python scripts/probe_readings_more.py csv     # free: from the cache, with the verdicts

MODEL is eleven_v4, bulbul:v4-flash or gemini-3.8-flash-tts. Items come in sets:
- A, B: the probe's first and second value of each kind (config/probe_plan.yaml). eleven_v4 has A already and
  bulbul:v4-flash has both, in data/probe/readings.csv; those are not asked for again.
- C: values that went wrong on the older models in longer lines, now in one-value sentences.
- line: whole call lines that eleven_v3 misread, sent to eleven_v4 as they were.
`rewrite` sends the words of `voice_ai.text.spoken.say` for each item judged odd or wrong. The text sent
is kept in data/probe/readings_more.csv and reused, so a later change to that module changes nothing here.
"tn-on" and "en-IN" rows try an ElevenLabs setting on the items eleven_v4 misread.

Verdicts are by hand from Saaras v4 verbatim transcripts, with the probe's rule. Wrong: the value is changed
or part of it is lost. Odd: recoverable, but not how a person would say it in that language. An item with no
verdict yet is "unjudged", never "correct".
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import soundfile as sf

from voice_ai.analysis.probe import StudyGuard, load_plan, study_calls
from voice_ai.cache.store import CacheMiss, CacheStore, cached_synth
from voice_ai.contracts import SynthRequest
from voice_ai.cost.guard import CostGuard, OverBudget
from voice_ai.providers.registry import get_provider
from voice_ai.stt import get_transcriber

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/probe/readings_more.csv"
LEDGER = ROOT / "out/readings_more_ledger.jsonl"
MAX_INR = {"sarvam": 6.0, "sarvam_stt": 10.0}
MAX_CHARS = {"elevenlabs": 3500}
MAX_NEW_MB = 59
MODELS = {"eleven_v4": "elevenlabs", "bulbul:v4-flash": "sarvam", "gemini-3.8-flash-tts": "gemini"}
GEMINI_GAP_S = 22.0  # 3 requests a minute, with a margin

# Set C: kind -> language -> (value as written, canonical value, kind for say()).
HARD = {
    "paise": {"hi": ("₹8,975.50", "8975.50", "amount"), "mr": ("₹2,344.75", "2344.75", "amount"),
              "gu": ("₹1,013.30", "1013.30", "amount"), "en": ("₹6,215.15", "6215.15", "amount")},
    "clock": {"hi": ("शाम 5:55 बजे", "17:55", "time"), "mr": ("रात्री 9:05 वाजता", "21:05", "time"),
              "gu": ("સાંજે 7:45 વાગ્યે", "19:45", "time"), "en": ("4:05 PM", "16:05", "time")},
    "date2": {"hi": ("05/04/2027", "2027-04-05", "date"), "mr": ("03/08/2027", "2027-08-03", "date"),
              "gu": ("09/10/2027ના રોજ", "2027-10-09", "date"), "en": ("06/02/2027", "2027-02-06", "date")},
    "tollfree": {k: ("1800 220 115", "1800220115", "phone") for k in ("hi", "mr", "gu", "en")},
    "pin": {k: ("3663", "3663", "code") for k in ("hi", "mr", "gu", "en")},
    # Day and month both under 13, in Indian English only: is the date read month first every time?
    "date3": {"en": ("05/04/2027", "2027-04-05", "date")},
    "date4": {"en": ("09/10/2027", "2027-10-09", "date")},
    "date5": {"en": ("08/09/2027", "2027-09-08", "date")},
}
CARRIER_OF = {"paise": "amount", "clock": "time", "date2": "date", "date3": "date", "date4": "date",
              "date5": "date", "tollfree": "phone", "pin": "code"}
OWN_CARRIER = {("clock", "hi"): "मीटिंग {v} है।", ("clock", "mr"): "भेट {v} आहे.",
               ("clock", "gu"): "મુલાકાત {v} છે.", ("date2", "gu"): "મુલાકાત {v} છે."}
SUFFIX = {("date2", "gu"): "ના રોજ"}  # kept when the date in front of it is rewritten
CANONICAL = {"₹12,450": "12450", "₹3,07,500": "307500", "09/01/2027": "2027-01-09", 
             "23/11/2027": "2027-11-23",
             "98765 43210": "9876543210", "70058 00614": "7005800614", "6:30 PM": "18:30",
             "11:45 AM": "11:45",
             "482913": "482913", "006152": "006152", "KB47D9": "KB47D9", "MH12-PN-0086": "MH12PN0086"}
SAY_KIND = {"otp": "code"}
LINES = {
    "gu-b01": "જલ્પા માંકડ જી, કાપડના ગયા માલના ₹2.35 લાખ હજી મળ્યા નથી, 15 માર્ચના રોજ હિસાબ બંધ થશે.",
    "mr-b03": "मधुरा लेले जी, पाणीपट्टीचे ₹2,344.75 बाकी आहेत. अडचण असल्यास 91122 33004 वर बोला.",
    "gu-b03": "વીમાનું આવતું પ્રીમિયમ ₹18,205 છે, જે 09/10/2027ના રોજ ભરવાનું થાય છે. પૂછપરછ 1800 106 070 પર કરો.",
    "mr-b07": "लॉगिनसाठी आपला संकेतांक 909909 आहे. तो रात्री 9:05 वाजता बंद होईल, म्हणजे 3 मिनिटांत.",
    "mr-b06": "नवीन मोबाईल जोडण्यासाठी ॲपमध्ये W7K2D9 टाका. आपण हे केले नसेल तर 1800 220 115 वर कळवा.",
}
# ElevenLabs settings tried on the items eleven_v4 misread: is there a switch that fixes them?
SWITCHED = """en-date0 en-date2 en-date3 en-date4 en-date5 en-date1 en-amount1 hi-clock mr-clock
    gu-clock""".split()
SWITCHES = {"tn-on": {"apply_text_normalization": "on"}, "en-IN": {"language_code": "en-IN"}}
# Verdicts by hand. An item in neither table is "unjudged"; "<item> rewrite" is the same item sent as words.
CORRECT = {
    "eleven_v4": """hi-amount1 mr-amount1 gu-amount1 hi-date1 mr-date1 gu-date1 hi-phone1 mr-phone1 gu-phone1
        en-phone1 hi-otp1 mr-otp1 gu-otp1 en-otp1 hi-time1 mr-time1 gu-time1 en-time1 hi-paise mr-paise
        gu-paise en-paise en-clock hi-date2 mr-date2 gu-date2 hi-tollfree mr-tollfree gu-tollfree en-tollfree
        hi-pin mr-pin gu-pin en-pin gu-b01 mr-b03 gu-b03 mr-b07 mr-b06""",
    "bulbul:v4-flash": """hi-clock en-clock hi-date2 mr-date2 en-date2 en-date3 en-date4 hi-tollfree
        mr-tollfree gu-tollfree en-tollfree hi-pin mr-pin gu-pin en-pin""",
    "gemini-3.8-flash-tts": "hi-amount0 mr-amount0 gu-amount0 en-amount0",
}
REWRITES_CORRECT = {
    "eleven_v4": """en-date0 en-date1 en-date2 en-date3 en-date4 en-date5 en-amount1 hi-clock mr-clock
        gu-clock""",
    "bulbul:v4-flash": """mr-amount0 gu-amount0 mr-amount1 gu-amount1 hi-time0 mr-time0 gu-time0 hi-time1
        mr-time1 gu-time1 hi-code0 mr-code0 gu-code0 hi-code1 mr-code1 gu-code1 hi-paise mr-paise gu-paise
        en-paise mr-clock gu-clock gu-date2""",
}
_DOUBLED = "clock word doubled"
_PAISE = "paise read as decimals"
_US = "US order: month first"
_NO_MONTH = "month not named: the three numbers are read out, day first"
_TN = "apply_text_normalization on: the same reading"
JUDGED = {
    "eleven_v4": {
        "en-date0 en-IN": ("rejected", "HTTP 400 unsupported_language"),
        **{f"{k}-code1": ("correct", "the hyphens are spoken") for k in ("hi", "mr", "gu", "en")},
        "en-amount1": ("odd", "'three hundred seven thousand', where Indian English says lakh"),
        "en-date1": ("odd", "'November twenty third': month first, but no other date fits"),
        **{f"{k}-clock": ("odd", _DOUBLED) for k in ("hi", "mr", "gu")},
        "en-date2": ("wrong", f"{_US}: June second"), "en-date3": ("wrong", f"{_US}: May fourth"),
        "en-date4": ("wrong", f"{_US}: September tenth"), "en-date5": ("wrong", f"{_US}: August ninth"),
    },
    "bulbul:v4-flash": {
        "hi-paise": ("odd", _PAISE), "en-paise": ("odd", _PAISE),
        "mr-paise": ("odd", f"{_PAISE}; English 'rupees'"),
        "gu-paise": ("odd", f"{_PAISE}; English 'rupees'"),
        "mr-clock": ("odd", _DOUBLED), "gu-clock": ("odd", _DOUBLED),
        "gu-date2": ("odd", "'zero nine by ten by': month not named"),
        "en-date5": ("correct", "heard 'eight September', not 'eighth': may be the recogniser"),
        "mr-amount0 rewrite": ("correct", "heard रुपया for रुपये; two other modes give the right amount"),
    },
    "gemini-3.8-flash-tts": {
        **{f"{k}-date0": ("odd", _NO_MONTH) for k in ("hi", "mr", "gu")},
        "en-date0": ("odd", "month not named; heard 'O nine of one of', which may be the recogniser"),
    },
}
FIELDS = ["model", "language", "set", "item", "kind", "written", "text", "heard", "verdict", "note",
          "rewrite_text", "rewrite_heard", "rewrite_verdict", "rewrite_note", "duration_s", "latency_ms",
          "rewrite_duration_s", "rewrite_latency_ms"]


def items(model: str) -> list[dict]:
    """Every item for a model, most wanted first. `done` marks those already in readings.csv."""
    study = load_plan(ROOT / "config/probe_plan.yaml").study
    vendor = next(v for v in study.vendors if v.model == model).model_copy(update={"value_sentences": 2})
    recorded = {"eleven_v4": "A", "bulbul:v4-flash": "AB"}.get(model, "")
    out = []
    for c in study_calls(study, vendor):
        if c.section != "value":
            continue
        which = "AB"[int(c.item[-1])]
        lang, short = c.item.split("-", 1)
        carrier = study.carriers[c.request.language][c.variant]
        out.append({"model": model, "set": which, "item": c.item, "kind": c.variant, "written": c.value,
                    "request": c.request, "carrier": carrier, "canonical": CANONICAL[c.value],
                    "say": SAY_KIND.get(c.variant, c.variant), "suffix": "", "done": which in recorded})
    hard = []
    for kind, table in HARD.items():
        for lang, (written, canonical, say_kind) in table.items():
            carrier = OWN_CARRIER.get((kind, lang)) or study.carriers[f"{lang}-IN"][CARRIER_OF[kind]]
            request = out[0]["request"].model_copy(update={"text": carrier.format(v=written),
                                                           "language": f"{lang}-IN"})
            hard.append({"model": model, "set": "C", "item": f"{lang}-{kind}", "kind": kind,
                         "written": written, "request": request, "carrier": carrier,
                         "canonical": canonical, "say": say_kind, "done": False,
                         "suffix": SUFFIX.get((kind, lang), "")})
    # Gemini may be cut off by its quota, so the second values of the same kinds come last there.
    first, second = [x for x in out if x["set"] == "A"], [x for x in out if x["set"] == "B"]
    ordered = first + hard + second if model.startswith("gemini") else first + second + hard
    if model == "eleven_v4":
        ordered += [{"model": model, "set": "line", "item": k, "kind": "line", "written": "", "done": False,
                     "request": out[0]["request"].model_copy(update={"text": t, "language": f"{k[:2]}-IN"})}
                    for k, t in LINES.items()]
        misread = [x for x in ordered if x["item"] in SWITCHED]
        for name, params in SWITCHES.items():
            ordered += [x | {"set": name, "item": f"{x['item']} {name}", "done": False,
                             "request": x["request"].model_copy(update={"params": params})}
                        for x in misread if name != "en-IN" or x["item"] == "en-date0"]
    return ordered


def load_rows() -> dict[tuple[str, str], dict]:
    if not OUT.exists():
        return {}
    with OUT.open(encoding="utf-8") as f:
        return {(r["model"], r["item"]): r for r in csv.DictReader(f)}


def verdicts() -> dict[str, dict[str, tuple[str, str]]]:
    """model -> item (or item + " rewrite") -> (verdict, note)."""
    out = {m: {k: ("correct", "") for k in CORRECT[m].split()} | JUDGED[m] for m in MODELS}
    out["eleven_v4"]["en-date0"] = ("wrong", f"{_US}: September first")  # as in readings.csv
    for item in SWITCHED:  # nothing changed
        out["eleven_v4"][f"{item} tn-on"] = (out["eleven_v4"][item][0], _TN)
    for m, fixed in REWRITES_CORRECT.items():
        out[m] = {f"{k} rewrite": ("correct", "") for k in fixed.split()} | out[m]
    return out


def earlier() -> dict[tuple[str, str, str], dict]:
    with (ROOT / "data/probe/readings.csv").open(encoding="utf-8") as f:
        return {(r["model"], r["language"], r["written"]): r for r in csv.DictReader(f)}


def spoken(x: dict) -> str:
    from voice_ai.text.spoken import say

    style = {"groups": [4, 3, 3]} if x["kind"] == "tollfree" else {}  # as it is written
    said = say(x["say"], x["canonical"], x["request"].language, **style)
    return x["carrier"].format(v=said + x["suffix"])


class LeanStore(CacheStore):
    """The shared cache without the vendor's raw answer, which holds the same audio again as base64.

    It halves the disk used. Timings, latency and audio are kept as for any other entry.
    """

    def put(self, req, result, digest):
        return super().put(req, result.model_copy(update={"raw_response_path": None}), digest)


class Voice:
    """One model behind the cache: paced and stopped as its quota needs."""

    def __init__(self, model: str, mode: str | None):
        self.model, self.name = model, MODELS[model]
        self.scratch = Path(tempfile.mkdtemp(prefix="readings-", dir=SCRATCH)) if SCRATCH else None
        self.provider = get_provider(self.name, out_dir=self.scratch)
        self.provider.http.max_attempts = 1
        self.store = LeanStore(mode=mode)
        LEDGER.parent.mkdir(exist_ok=True)
        self.guard = StudyGuard(LEDGER, CostGuard.from_settings(), MAX_INR, MAX_CHARS)
        self.stt = get_transcriber("sarvam", store=self.store, guard=self.guard)
        self.last, self.refused, self.sent, self.new_mb = 0.0, 0, 0, 0.0

    def cached(self, request: SynthRequest):
        try:
            return cached_synth(self.provider, request, CacheStore(self.store.root, "replay"))
        except CacheMiss:
            return None

    def ask(self, request: SynthRequest):
        """The answer, from the cache if it is there. Raises SystemExit when the vendor must be left alone."""
        hit = self.cached(request)
        if hit is not None or self.store.mode == "replay":
            return hit
        used = json.loads(DISK.read_text()) if DISK.exists() else 0.0
        if used > MAX_NEW_MB:
            raise SystemExit(f"stop: {used:.0f} MB of new cache entries")
        while True:
            if self.name == "gemini":
                time.sleep(max(0.0, self.last + GEMINI_GAP_S - time.monotonic()))
            self.last = time.monotonic()
            result = cached_synth(self.provider, request, self.store, guard=self.guard)
            self.sent += 1
            if self.scratch:
                for f in self.scratch.iterdir():
                    f.unlink()
            if result.status.value == "ok":
                self.refused = 0
                folder = self.store.entry_dir(self.name, result.request_hash)
                DISK.write_text(json.dumps(used + sum(f.stat().st_size for f in folder.iterdir()) / 1e6))
                return result
            detail = (result.error_detail or "")[:600]
            print(f"  {result.status.value} {result.error_code}: {detail}", flush=True)
            if self.name != "gemini" or result.error_code != 429:
                raise SystemExit(f"stop {self.model}: {result.status.value} {result.error_code}")
            self.refused += 1
            if self.refused >= 3:
                raise SystemExit(f"stop {self.model}: three 429s in a row")
            time.sleep(60 * self.refused)

    def hear(self, result, language: str, **params) -> str:
        return self.stt.transcribe(result.audio_path, language, **params).text


SCRATCH: str | None = None
DISK = ROOT / "out/readings_more_mb.json"


def save(rows: dict[tuple[str, str], dict]) -> None:
    order = {m: i for i, m in enumerate(MODELS)}
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (order[r["model"]], r["set"], r["item"])))


def fill(x: dict, voice: Voice, row: dict, rewrite: bool) -> dict:
    """Ask for one item (or its rewrite) and put what was heard into its row."""
    request = x["request"]
    pre = ""
    if rewrite:
        row["rewrite_text"] = row.get("rewrite_text") or spoken(x)
        request, pre = request.model_copy(update={"text": row["rewrite_text"]}), "rewrite_"
    result = voice.ask(request)
    if result is None or result.audio_path is None:
        return row
    row[f"{pre}heard"] = voice.hear(result, request.language)
    row[f"{pre}duration_s"] = round(sf.info(str(result.audio_path)).duration, 2)
    row[f"{pre}latency_ms"] = round(result.latency_ms)
    return row


def base_row(x: dict) -> dict:
    return {"model": x["model"], "language": x["request"].language, "set": x["set"], "item": x["item"],
            "kind": x["kind"], "written": x["written"], "text": x["request"].text}


def judge(rows: dict[tuple[str, str], dict]) -> None:
    given = verdicts()
    for (model, item), r in rows.items():
        if r["set"] in ("A", "B") and not r.get("verdict") and (old := earlier().get(
                (model, r["language"], r["written"]))):
            r["verdict"], r["note"] = old["verdict"], f"from readings.csv: {old['note']}".rstrip(": ")
        for key, pre in ((item, ""), (f"{item} rewrite", "rewrite_")):
            if key in given.get(model, {}):
                r[f"{pre}verdict"], r[f"{pre}note"] = given[model][key]
            elif r.get(f"{pre}heard") and not r.get(f"{pre}verdict"):
                r[f"{pre}verdict"] = "unjudged"


def main(mode: str, model: str = "") -> None:
    rows = load_rows()
    if mode == "plan":
        for m, name in MODELS.items():
            new = [x for x in items(m) if not x["done"]]
            p = get_provider(name)
            print(m, len(new), "new items", sum(len(x["request"].text) for x in new), "characters",
                  f"INR {sum(p.estimate_cost(x['request']) for x in new):.2f}")
        return
    if mode == "csv":
        for m in MODELS:
            voice = Voice(m, "replay")
            for x in items(m):
                key = m, x["item"]
                if key in rows or not x["done"]:
                    row = fill(x, voice, rows.get(key) or base_row(x), False)
                    if row.get("rewrite_text"):
                        row = fill(x, voice, row, True)
                    if row.get("heard") or x["set"] == "en-IN":
                        rows[key] = row
        for r in rows.values():
            for k in ("verdict", "note", "rewrite_verdict", "rewrite_note"):
                r[k] = ""
        judge(rows)
        save(rows)
        return
    voice = Voice(model, None)
    before = voice.guard.spent()
    todo = items(model)
    if mode == "pilot":
        todo = [x for x in todo if not x["done"]][:3]
    elif mode == "default":
        todo = [x for x in todo if not x["done"]]
    elif mode == "rewrite":
        def bad(x: dict) -> bool:
            r = rows.get((model, x["item"]))
            r = r or earlier().get((model, x["request"].language, x["written"]), {})
            return x["set"] in ("A", "B", "C") and r.get("verdict") in ("odd", "wrong")
        todo = [x for x in todo if bad(x)]
        print(len(todo), "to rewrite,", sum(len(spoken(x)) for x in todo), "characters", flush=True)
    try:
        for x in todo:
            key = model, x["item"]
            row = rows.get(key) or base_row(x)
            if mode == "rewrite" and not row.get("heard"):
                row = fill(x, voice, row, False)  # already in the cache
            row = fill(x, voice, row, mode == "rewrite")
            rows = {**load_rows(), key: row}  # another model's run may have saved since
            save(rows)
            pre = "rewrite_" if mode == "rewrite" else ""
            print(f"{x['item']:12} {row.get(pre + 'text') or row['text']}\n{'':12} {row.get(pre + 'heard')}",
                  flush=True)
    except (OverBudget, SystemExit) as e:
        print(e)
    rows = load_rows()
    judge(rows)
    save(rows)
    if voice.scratch:
        shutil.rmtree(voice.scratch, ignore_errors=True)
    print("before", before, "\nnow", voice.guard.spent(), f"\n{voice.sent} requests sent,",
          DISK.read_text() if DISK.exists() else 0, "MB of new cache entries so far")


if __name__ == "__main__":
    if "--scratch" in sys.argv:
        at = sys.argv.index("--scratch")
        SCRATCH = sys.argv[at + 1]
        del sys.argv[at : at + 2]
    main(*sys.argv[1:])
