"""Build the dictation page: the listener hears a phone message and types the values in it.

uv run --no-sync python scripts/build_dictation.py [--manifest <pilot manifest>] [--out site/dictate]

Free and offline. Written to --out: index.html, style.css and app.js (their source is at the end of this
file), clips/, manifest.js (all the page needs) and key.json (the arm and the answers; the page never loads
it). The same manifest gives the same page. Only the `play_arm` clip of each line is used, and only
values with `ask: true` get a field. The score: scripts/score_dictation.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site/dictate"
FORMAT = "delivery-pilot/1"
LANGS = ("hi", "mr", "gu", "en")
BITRATE, RATE = "48k", 16000  # as in build_check.py: 16 kHz MP3 plays everywhere, 8 kHz MP3 does not

# The form of a right answer, by kind. A manifest in another form is refused: the scorer compares with it.
CANONICAL = {
    "code": r"[A-Z0-9]+",
    "phone": r"[0-9]+",
    "amount": r"[0-9]+\.[0-9]{2}",
    "date": r"[0-9]{4}-[0-9]{2}-[0-9]{2}",
    "time": r"([01][0-9]|2[0-3]):[0-5][0-9]",
    "quantity": r"[0-9]+(\.[0-9]+)?",
}
# The unit after a quantity, for its label: "the number" alone does not say which number in the line.
UNITS = {
    "hours": r"hours?\b|hrs?\b|घंट|घण्ट|तास|કલાક",
    "minutes": r"minutes?\b|mins?\b|मिनट|मिनिट|મિનિટ",
    "days": r"days?\b|दिन(?!ां)|दिवस|દિવસ",
    "weeks": r"weeks?\b|हफ़्त|हफ्त|सप्ताह|आठवड|અઠવાડિ",
    "months": r"months?\b|महीन|महिन|મહિન",
    "years": r"years?\b|साल|वर्ष|વર્ષ",
    "kilograms": r"kilo(gram)?s?\b|kgs?\b|किलो(?!मी)|કિલો(?!મી)",
    "kilometres": r"kilomet(re|er)s?\b|kms?\b|किलोमी|કિલોમી",
    "litres": r"lit(re|er)s?\b|लीटर|लिटर|લિટર",
}


def digest(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


# ---- the manifest


def load(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"{path}: not there. The pilot clips have to be made first")
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit(f"{path}: not JSON ({e})") from None
    if m.get("format") != FORMAT:
        raise SystemExit(f"{path}: format is {m.get('format')!r}, this script reads {FORMAT!r}")
    faults, seen, folder = [], set(), path.parent.resolve()
    for line in m["lines"]:
        name = line["id"]
        if name in seen:
            faults.append(f"{name}: the id comes twice")
        seen.add(name)
        if line["lang"] not in LANGS:
            faults.append(f"{name}: language {line['lang']!r}")
        clip = line["clips"].get(line["play_arm"])
        if not clip:
            faults.append(f"{name}: no clip for {line['play_arm']!r}")
        elif not (folder / clip).resolve().is_relative_to(folder):
            faults.append(f"{name}: {clip} is outside {folder}")
        elif not (folder / clip).is_file():
            faults.append(f"{name}: {clip} is not there")
        if not any(v["ask"] for v in line["values"]):
            faults.append(f"{name}: no value to ask")
        for v in line["values"]:
            form = CANONICAL.get(v["kind"])
            if v["ask"] and not (form and re.fullmatch(form, str(v["answer"]))):
                faults.append(f"{name}: {v['kind']} answer {v['answer']!r} is not in the agreed form")
    if not m["lines"]:
        faults.append("no lines")
    if faults:
        raise SystemExit("\n".join([f"{path}: {len(faults)} faults, nothing built", *faults]))
    return m


def unit_of(value: dict, text: str) -> str | None:
    """The unit written after a quantity, in English; None if it is not one we know or not clear."""
    written = value["written"]
    after = text.split(written)[1] if text.count(written) == 1 else ""
    rest = re.sub(r"^[\s\d.,-]+", "", written + after)
    return next((name for name, form in UNITS.items() if re.match(form, rest, re.IGNORECASE)), None)


def fields(line: dict) -> list[dict]:
    """What the page needs to ask for each value: kind, unit, and which one if the line has several alike."""
    values = sorted(line["values"], key=lambda v: v["index"])
    looks = [(v["kind"], unit_of(v, line["text"]) if v["kind"] == "quantity" else None) for v in values]
    many, so_far, out = Counter(looks), Counter(), []
    for v, look in zip(values, looks, strict=True):
        so_far[look] += 1
        if v["ask"]:
            field = {"kind": look[0]}
            if look[1]:
                field["unit"] = look[1]
            if many[look] > 1:
                field |= {"nth": so_far[look], "of": many[look]}
            out.append(field)
    return out


def make_sets(m: dict) -> dict[str, list[dict]]:
    """The trials of each language, in an order fixed by the manifest's seed."""
    seed, sets = m["seed"], {}
    for lang in LANGS:
        trials = [{
            "id": "d" + digest(seed, "trial", m["run"], line["id"])[:10],
            "clip": f"clips/{digest(seed, 'clip', m['run'], line['id'])[:12]}.mp3",
            "fields": fields(line), "line": line,
        } for line in sorted(m["lines"], key=lambda x: x["id"]) if line["lang"] == lang]
        random.Random(f"{seed}-{lang}-order").shuffle(trials)
        sets[lang] = trials
    return sets


# ---- the files


def to_mp3(source: Path, dest: Path):
    done = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source),
         "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-ac", "1", "-ar", str(RATE),
         "-c:a", "libmp3lame", "-b:a", BITRATE, str(dest)], capture_output=True)
    if done.returncode:
        raise SystemExit(f"ffmpeg failed on {source}: {done.stderr.decode(errors='replace')[-500:]}")


def build(source: Path, out: Path = SITE) -> dict:
    import soundfile as sf

    m = load(source)
    sets = make_sets(m)
    trials = [t for ts in sets.values() for t in ts]
    shutil.rmtree(out / "clips", ignore_errors=True)
    (out / "clips").mkdir(parents=True)
    seconds, jobs = {}, []
    for t in trials:
        clip = source.parent / t["line"]["clips"][t["line"]["play_arm"]]
        seconds[t["id"]] = sf.info(clip).duration
        jobs.append((clip, out / t["clip"]))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: to_mp3(*job), jobs))

    stamp = hashlib.sha256()
    for t in trials:
        asked = [v["answer"] for v in t["line"]["values"] if v["ask"]]
        stamp.update(json.dumps([t["id"], t["fields"], asked]).encode() + (out / t["clip"]).read_bytes())
    build_id = stamp.hexdigest()[:8]
    # Only what the page needs. Nothing here may tell which reading is played, or what was said.
    page = {"build": build_id, "sets": {
        lang: {"seconds": round(sum(seconds[t["id"]] for t in ts)),
               "trials": [{k: t[k] for k in ("id", "clip", "fields")} for t in ts]}
        for lang, ts in sets.items()}}
    key = {"build": build_id} | {k: m.get(k) for k in ("run", "provider", "model", "channel", "seed")}
    key["trials"] = {t["id"]: {
        "line": t["line"]["id"], "lang": t["line"]["lang"], "arm": t["line"]["play_arm"],
        "source": t["line"]["clips"][t["line"]["play_arm"]], "clip": t["clip"], "text": t["line"]["text"],
        "values": [{k: v[k] for k in ("index", "kind", "written", "answer")}
                   for v in sorted(t["line"]["values"], key=lambda v: v["index"]) if v["ask"]],
    } for t in trials}
    # A script, because a page opened from disk may load scripts but not JSON.
    (out / "manifest.js").write_text(
        f"window.DICTATION = {json.dumps(page, ensure_ascii=False, indent=1)};\n", encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, content in (("index.html", INDEX), ("style.css", STYLE), ("app.js", APP)):
        (out / name).write_text(content, encoding="utf-8")
    return {"build": build_id, "sets": sets, "seconds": seconds}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path, default=ROOT / "out/delivery/pilot/manifest.json")
    p.add_argument("--out", type=Path, default=SITE)
    args = p.parse_args()
    done = build(args.manifest, args.out)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) / 1e6
    print(f"{args.out}: build {done['build']}, {len(done['seconds'])} clips, {size:.1f} MB")
    for lang, ts in done["sets"].items():
        if ts:
            arms = Counter(t["line"]["play_arm"] for t in ts)
            print(f"  {lang}: {len(ts)} clips, {sum(len(t['fields']) for t in ts)} values, "
                  f"{sum(done['seconds'][t['id']] for t in ts):.0f} s of audio. "
                  + ", ".join(f"{arm} {n}" for arm, n in sorted(arms.items())))


# ---- the page. Its look and its habits are those of site/check/.

INDEX = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dictation</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="style.css">
</head>
<body>
<main>
  <noscript><p>This page needs JavaScript.</p></noscript>
  <p id="problem" role="alert" hidden></p>

  <section id="start" hidden>
    <h1>Dictation</h1>
    <p>These are phone messages. You will hear each one once, as on a call. Think of yourself with a pen and paper
      by the phone, and type what you would write down.</p>
    <ul class="rules">
      <li>You can type while the message plays.</li>
      <li>If you must, you can play it one more time. Type what you caught first: what is there before the second
        play is kept as your first answer.</li>
      <li>If you did not get a value, tick “Could not catch it”.</li>
      <li>After you save, you cannot go back to that message.</li>
    </ul>
    <h2>Choose a language you speak</h2>
    <p class="note">Use headphones if you can. Your answers are kept, so you can stop and come back.</p>
    <div id="langs"></div>
  </section>

  <section id="trial" hidden>
    <p id="progress"></p>
    <progress id="bar" aria-hidden="true"></progress>
    <h1>Type what you would write down</h1>
    <button id="play" class="play" type="button">Play</button>
    <p id="plays" class="note" aria-live="polite"></p>
    <button id="broken" type="button" hidden>The sound does not play: skip this one</button>
    <div id="fields"></div>
    <fieldset id="pace" class="mark">
      <legend>How was the pace?</legend>
      <div class="choices three">
        <label><input type="radio" name="pace" value="too fast"><span>Too fast</span></label>
        <label><input type="radio" name="pace" value="about right"><span>About right</span></label>
        <label><input type="radio" name="pace" value="too slow"><span>Too slow</span></label>
      </div>
    </fieldset>
    <fieldset id="person" class="mark">
      <legend>Would a person say it like this?</legend>
      <div class="choices">
        <label><input type="radio" name="person" value="yes"><span>Yes</span></label>
        <label><input type="radio" name="person" value="no"><span>No</span></label>
      </div>
    </fieldset>
    <label id="note-label" for="note">Anything to note? <span class="note">You can leave this empty.</span></label>
    <textarea id="note" rows="2"></textarea>
    <p id="nudge" role="status"></p>
    <button id="save" class="main" type="button">Save and go on</button>
    <p id="keys" class="note">Keyboard: <kbd>F2</kbd> plays, also while you type. <kbd>Enter</kbd> goes to the next
      field. <kbd>Ctrl</kbd> + <kbd>Enter</kbd> saves.</p>
    <button id="stop" class="quiet" type="button">Stop for now</button>
  </section>

  <section id="end" hidden>
    <h1>Done, thank you</h1>
    <p id="end-text"></p>
    <button id="download" type="button">Download the file again</button>
    <p>When you have done all the languages you want, run this in the project folder:</p>
    <pre>uv run --no-sync python scripts/score_dictation.py ~/Downloads/dictation-*.json</pre>
    <button id="again" class="main" type="button">Choose another language</button>
  </section>

  <audio id="audio" preload="auto"></audio>
</main>
<script src="manifest.js"></script>
<script src="app.js"></script>
</body>
</html>
"""  # noqa: E501

STYLE = r""":root {
  color-scheme: light dark;
  --back: #fff; --ink: #111; --soft: #4a4a4a; --line: #767676; --act: #0b4fb3; --on-act: #fff; --alert: #a30000;
}
@media (prefers-color-scheme: dark) {
  :root { --back: #121212; --ink: #f4f4f4; --soft: #c4c4c4; --line: #8c8c8c; --act: #9cc4ff; --on-act: #0a1a33; --alert: #ffaba3; }
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0; background: var(--back); color: var(--ink); font-size: 1.25rem; line-height: 1.5;
  font-family: system-ui, "Segoe UI", Roboto, "Nirmala UI", "Noto Sans Devanagari", "Noto Sans Gujarati",
    "Kohinoor Devanagari", "Kohinoor Gujarati", "Lohit Devanagari", "Lohit Gujarati", sans-serif;
}
main { max-width: 34rem; margin: 0 auto; padding: 1rem 1rem 3rem; }
h1 { font-size: 2rem; line-height: 1.3; margin: .5rem 0 1rem; }
h2 { font-size: 1.4rem; margin: 2rem 0 .5rem; }
h3 { font-size: 1.25rem; margin: 0; }
p { margin: 0 0 1rem; }
.note { color: var(--soft); font-size: 1.05rem; font-weight: 400; }
#problem, #nudge { color: var(--alert); font-weight: 600; }
#nudge { min-height: 1.5em; margin: .5rem 0 0; }
#trial h1 { font-size: 1.5rem; margin: .5rem 0; }
#progress { margin-bottom: .25rem; }
progress { width: 100%; height: .6rem; accent-color: var(--act); }

fieldset { border: 0; margin: 1.25rem 0 0; padding: 0; min-width: 0; }
legend, #note-label { font-weight: 600; padding: 0; }
#fields fieldset { border-top: 1px solid var(--line); padding-top: .5rem; }
#fields legend { float: left; width: 100%; }
#fields legend + * { clear: both; }
.hint { margin: 0; }
input:not([type=radio], [type=checkbox]), select, textarea {
  display: block; width: 100%; min-width: 0; min-height: 3.25rem; font: inherit; color: var(--ink); background: var(--back);
  border: 2px solid var(--line); border-radius: .5rem; padding: .4rem .6rem;
}
textarea { resize: vertical; margin-top: .25rem; }
input:disabled, select:disabled { opacity: .55; }
.parts { display: grid; gap: .5rem; margin-top: .25rem; }
.parts.date { grid-template-columns: 4.5rem 1fr 6rem; }
.parts.time { grid-template-columns: 1fr 1fr 1.4fr; }
.parts label { font-size: 1.05rem; color: var(--soft); min-width: 0; }
.miss { display: inline-flex; align-items: center; gap: .6rem; min-height: 3rem; cursor: pointer; }
.miss input { width: 1.5rem; height: 1.5rem; margin: 0; accent-color: var(--act); }
#note-label { display: block; margin-top: 1.25rem; }

.choices { display: grid; grid-template-columns: repeat(2, 1fr); gap: .75rem; margin-top: .25rem; }
.choices.three { grid-template-columns: repeat(3, 1fr); }
.choices label { position: relative; display: block; }
.choices input { position: absolute; opacity: 0; inset: 0; width: 100%; height: 100%; margin: 0; cursor: pointer; }
.choices span {
  display: flex; align-items: center; justify-content: center; text-align: center; min-height: 3.5rem; font-weight: 600;
  border: 2px solid var(--line); border-radius: .5rem; padding: .25rem .5rem; line-height: 1.25;
}
.choices input:checked + span { background: var(--act); border-color: var(--act); color: var(--on-act); }
.choices input:focus-visible + span { outline: 4px solid var(--ink); outline-offset: 2px; }

button {
  display: block; width: 100%; min-height: 3.5rem; font: inherit; border: 2px solid var(--line); border-radius: .5rem;
  background: var(--back); color: var(--ink); padding: .5rem 1rem;
  margin: .75rem 0; cursor: pointer; font-weight: 600; touch-action: manipulation;
}
button.main, button.play { background: var(--act); border-color: var(--act); color: var(--on-act); }
button.play { min-height: 5rem; font-size: 1.8rem; margin-bottom: .25rem; }
button.quiet { border: 0; font-weight: 400; text-decoration: underline; }
button:disabled { background: var(--back); color: var(--soft); border-color: var(--line); cursor: default; }
#stop { width: auto; padding: .5rem 0; }
:focus-visible { outline: 4px solid var(--ink); outline-offset: 2px; }
kbd { font: inherit; font-size: .9rem; border: 1px solid var(--line); border-radius: .3rem; padding: 0 .4rem; }
.lang { border-top: 1px solid var(--line); padding: 1rem 0 .5rem; }
.lang .note { margin: 0; }
.rules { padding-left: 1.25rem; margin: 0 0 1rem; }
.rules li { margin-bottom: .4rem; }
pre { font-size: 1rem; white-space: pre-wrap; overflow-wrap: anywhere; border: 1px solid var(--line); border-radius: .5rem; padding: .75rem; }
@media (pointer: coarse) { #keys { display: none; } }
@media (max-width: 26rem) { .choices, .choices.three { gap: .5rem; } .choices span { padding: .25rem; } }
"""  # noqa: E501

APP = r""""use strict";
(() => {
  const M = window.DICTATION;
  const $ = (id) => document.getElementById(id);
  const PLAYS = 2; // the first and one replay
  const LANGS = { hi: ["हिन्दी", "Hindi"], mr: ["मराठी", "Marathi"], gu: ["ગુજરાતી", "Gujarati"], en: ["English", ""] };
  const ORDINAL = ["first", "second", "third", "fourth", "fifth", "sixth"];
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December"];
  // Each kind: its name, a hint, and its inputs [name, label, keyboard or options].
  const KIND = {
    code: ["code", "English letters and digits. Spaces and hyphens do not matter.", [["value", "", "text"]]],
    phone: ["phone number", "Digits. Spaces do not matter.", [["value", "", "tel"]]],
    amount: ["amount in rupees", "In digits. If you heard paise, put them after a point.", [["value", "", "decimal"]]],
    date: ["date", "Leave a part empty if it was not said.", [
      ["day", "Day", "numeric"], ["month", "Month", MONTHS.map((m, i) => [String(i + 1), m])], ["year", "Year", "numeric"]]],
    time: ["time", "", [
      ["hour", "Hour", "numeric"], ["minute", "Minutes", "numeric"], ["half", "AM or PM", [["AM", "AM"], ["PM", "PM"]]]]],
    quantity: ["quantity", "In digits, with a point if it is not a whole number.", [["value", "", "decimal"]]],
  };

  // ---- kept in the browser. work[lang]: {session, started_at, answers, here, finished_at}. here is the clip on
  // screen, with what is typed so far, so a reload loses nothing and gives no extra replay:
  // {plays, started, typed: [{parts, missed}], first: null or a copy of typed at the replay, pace, person, note, warned}

  const STORE = "dictation:" + (M ? M.build : "");
  let state = { now: null, work: {} };
  function save() {
    try {
      localStorage.setItem(STORE, JSON.stringify(state));
    } catch (e) {
      problem("This browser is not saving your answers. Do not reload or close the page before the file has downloaded.");
    }
  }
  function load() {
    try {
      state = JSON.parse(localStorage.getItem(STORE)) || state;
    } catch (e) { /* save() reports it */ }
  }
  function problem(text) { $("problem").textContent = text; $("problem").hidden = false; }
  function show(id) {
    for (const s of ["start", "trial", "end"]) $(s).hidden = s !== id;
    window.scrollTo(0, 0);
  }
  function make(tag, className, text) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (text) e.textContent = text;
    return e;
  }
  const trialsOf = (lang) => M.sets[lang].trials;
  const nameOf = (lang) => LANGS[lang][1] || LANGS[lang][0];
  const copy = (x) => JSON.parse(JSON.stringify(x));

  // ---- start

  function button(text, kind, onclick) {
    const b = make("button", kind, text);
    b.type = "button";
    b.onclick = onclick;
    return b;
  }
  function minutesFor(lang, done) { // a guess: the sound one and a half times, 15 s a value, 15 s for the marks
    const all = trialsOf(lang), values = all.reduce((n, x) => n + x.fields.length, 0);
    const whole = 1.5 * M.sets[lang].seconds + 15 * values + 15 * all.length;
    return Math.max(1, Math.round(whole * (all.length - done) / all.length / 60));
  }
  function start() {
    state.now = null;
    save();
    show("start");
    const rows = Object.keys(LANGS).filter((lang) => M.sets[lang] && trialsOf(lang).length).map((lang) => {
      const w = state.work[lang], total = trialsOf(lang).length, n = w ? w.answers.length : 0;
      const row = make("div", "lang"), head = make("h3"), own = make("span", "", LANGS[lang][0]), note = make("p", "note");
      own.lang = lang;
      head.append(own, " " + LANGS[lang][1]);
      row.append(head, note);
      if (w && w.finished_at) {
        note.textContent = `Finished: ${total} of ${total}.`;
        row.append(button("Download the file again", "", () => download(lang)));
      } else {
        const minutes = minutesFor(lang, n), unit = minutes === 1 ? "minute" : "minutes";
        const messages = total === 1 ? "message" : "messages";
        note.textContent = n ? `${n} of ${total} done, about ${minutes} ${unit} left.` : `${total} ${messages}, about ${minutes} ${unit}.`;
        row.append(button((n ? "Continue " : "Start ") + nameOf(lang), "main", () => begin(lang)));
        if (n) row.append(button("Download what I have so far", "quiet", () => download(lang)));
      }
      return row;
    });
    if (!rows.length) problem("There is nothing to listen to in this build.");
    $("langs").replaceChildren(...rows);
  }
  function begin(lang) {
    state.now = lang;
    state.work[lang] = state.work[lang] || {
      session: Math.random().toString(36).slice(2, 10), started_at: new Date().toISOString(), answers: [], here: null,
    };
    save();
    trial();
  }

  // ---- the fields of one clip

  function labelOf(f) {
    const name = f.unit ? `number of ${f.unit}` : KIND[f.kind][0];
    if (!f.of) return `The ${name}`;
    return `The ${ORDINAL[f.nth - 1] || f.nth + "th"} ${name} you hear (of ${f.of})`;
  }
  function control(type, value) {
    let c;
    if (Array.isArray(type)) {
      c = make("select");
      c.append(new Option("", ""), ...type.map(([v, text]) => new Option(text, v)));
    } else {
      c = make("input");
      c.type = type === "tel" ? "tel" : "text";
      c.inputMode = type;
      c.spellcheck = false;
      c.setAttribute("autocorrect", "off");
      c.setAttribute("autocapitalize", type === "text" ? "characters" : "off");
    }
    c.autocomplete = "off";
    c.value = value;
    return c;
  }
  function field(f, i) {
    const [, hint, inputs] = KIND[f.kind], typed = work().here.typed[i];
    const box = make("fieldset"), parts = make("div", "parts " + f.kind);
    box.append(make("legend", "", labelOf(f)));
    if (hint) box.append(make("p", "note hint", hint));
    for (const [name, label, type] of inputs) {
      const c = control(type, typed.parts[name]);
      c.dataset.part = name;
      c.oninput = () => { typed.parts[name] = c.value; save(); };
      if (label) {
        const l = make("label", "", label);
        l.append(c);
        parts.append(l);
      } else {
        c.setAttribute("aria-label", labelOf(f));
        parts.append(c);
      }
    }
    const miss = make("label", "miss"), tick = make("input");
    tick.type = "checkbox";
    tick.checked = typed.missed;
    tick.onchange = () => { typed.missed = tick.checked; save(); unlock(); };
    miss.append(tick, "Could not catch it");
    box.append(parts, miss);
    return box;
  }
  function unlock() { // nothing to type before the first play, nor in a field ticked as not caught
    const here = work().here;
    [...$("fields").children].forEach((box, i) => {
      for (const c of box.querySelectorAll("input, select")) {
        c.disabled = !here.plays || (c.type !== "checkbox" && here.typed[i].missed);
      }
    });
  }

  // ---- one clip

  const audio = $("audio");
  let t = null, playing = false;
  const work = () => state.work[state.now];

  function trial() {
    const w = work(), all = trialsOf(state.now), n = w.answers.length;
    if (n >= all.length) return finish();
    t = all[n];
    w.here = w.here || {
      plays: 0, started: null, first: null, pace: "", person: "", note: "", warned: false,
      typed: t.fields.map((f) => ({ parts: Object.fromEntries(KIND[f.kind][2].map(([name]) => [name, ""])), missed: false })),
    };
    show("trial");
    $("progress").textContent = `${nameOf(state.now)}: ${n + 1} of ${all.length}`;
    $("bar").max = all.length;
    $("bar").value = n;
    $("nudge").textContent = "";
    $("broken").hidden = true;
    $("fields").replaceChildren(...t.fields.map(field));
    for (const mark of ["pace", "person"]) {
      for (const r of document.getElementsByName(mark)) r.checked = r.value === w.here[mark];
    }
    $("note").value = w.here.note;
    playing = false;
    audio.src = t.clip;
    if (all[n + 1]) new Audio(all[n + 1].clip).preload = "auto";
    buttons();
    unlock();
    if (document.activeElement) document.activeElement.blur(); // so that Space plays
  }
  function buttons() {
    if (!state.now || !work().here) return;
    const plays = work().here.plays, left = PLAYS - plays;
    $("play").disabled = playing || left < 1;
    $("play").textContent = playing ? "Playing…" : plays ? "Play again" : "Play";
    $("plays").textContent = left < 1 ? "No plays left." : plays ? "Type what you caught first. You can play it once more."
      : "You will hear it once. The fields open when it starts.";
  }
  async function play() {
    if (playing || work().here.plays >= PLAYS) return;
    playing = true;
    buttons();
    const mine = t, before = copy(work().here.typed); // what is there now is the first answer, if this is the replay
    try {
      audio.currentTime = 0;
      await audio.play();
    } catch (e) {
      if (mine === t && state.now) broken();
      return;
    }
    if (mine !== t || !state.now) return;
    const here = work().here;
    if (here.plays) here.first = before;
    here.plays += 1;
    here.started = here.started || Date.now();
    $("nudge").textContent = "";
    $("broken").hidden = true;
    save();
    buttons();
    unlock();
    if (!$("fields").contains(document.activeElement) && matchMedia("(pointer: fine)").matches) controls()[0].focus();
  }
  function broken() {
    playing = false;
    audio.load(); // or a second try would fail without asking for the file again
    buttons();
    const heard = work().here.plays; // a clip heard once has an answer worth keeping
    nudge("The sound did not play. Try again, or " + (heard ? "save what you have." : "skip this one."));
    $("broken").hidden = Boolean(heard);
    if (!heard) $("broken").scrollIntoView({ block: "center" });
  }
  function nudge(text, where) {
    $("nudge").textContent = text;
    if (where) where.focus();
  }

  // ---- saving a clip

  const filled = (typed) => Object.values(typed.parts).some((v) => v.trim());
  function lacking() { // what stops the save: [message, where to go], or null
    const here = work().here, boxes = [...$("fields").children];
    if (!here.plays) return ["Play the message first.", $("play")];
    for (const [i, typed] of here.typed.entries()) {
      if (!typed.missed && !filled(typed)) {
        return [`${labelOf(t.fields[i])}: type it, or tick “Could not catch it”.`, boxes[i].querySelector("[data-part]")];
      }
    }
    if (!here.warned) {
      for (const [i, typed] of here.typed.entries()) {
        const empty = typed.missed ? null : KIND[t.fields[i].kind][2].find(([name]) => !typed.parts[name].trim());
        if (empty) {
          here.warned = true;
          return [`${labelOf(t.fields[i])}: “${empty[1]}” is empty. Fill it in, or save again to leave it so.`,
            boxes[i].querySelector(`[data-part="${empty[0]}"]`)];
        }
      }
    }
    if (!here.pace) return ["Say how the pace was.", document.getElementsByName("pace")[0]];
    if (!here.person) return ["Say if a person would say it like this.", document.getElementsByName("person")[0]];
    return null;
  }
  function done(status) {
    const w = work(), here = w.here, at = Date.now(), first = here.first || here.typed;
    const asSaved = (typed) => ("value" in typed.parts ? typed.parts.value : typed.parts);
    audio.pause();
    w.answers.push({
      trial: t.id, status, replays: Math.max(0, here.plays - 1),
      fields: here.typed.map((typed, i) => ({
        first: asSaved(first[i]), first_filled: filled(first[i]), first_missed: first[i].missed,
        final: asSaved(typed), missed: typed.missed,
      })),
      pace: here.pace, person: here.person, note: here.note.trim(),
      response_ms: here.started ? at - here.started : null, answered_at: new Date(at).toISOString(),
    });
    w.here = null;
    save();
    trial();
  }
  function submit() {
    const stop = lacking();
    if (stop) nudge(...stop);
    else done("answered");
  }

  // ---- keyboard

  function controls() { // the way Enter goes: each input once, one stop for a set of choices, then the save button
    return [...$("trial").querySelectorAll("#fields input, #fields select, fieldset.mark, #note"), $("save")]
      .map((c) => (c.tagName === "FIELDSET" ? c.querySelector("input:checked") || c.querySelector("input") : c))
      .filter((c) => !c.disabled && c.type !== "checkbox");
  }
  function keys(e) {
    if ($("trial").hidden || e.altKey || e.metaKey || e.isComposing) return;
    const at = document.activeElement, idle = !at || at === document.body;
    if (e.key === "F2" || (e.code === "Space" && idle && !e.ctrlKey)) {
      e.preventDefault();
      if (!e.repeat) play();
    } else if (e.key === "Enter" && e.ctrlKey) {
      e.preventDefault();
      if (!e.repeat) submit();
    } else if (e.key === "Enter" && !e.ctrlKey && (at.tagName === "INPUT" || at.tagName === "SELECT")) {
      e.preventDefault();
      const next = controls().find((c) => c.name !== at.name || !c.name
        ? at.compareDocumentPosition(c) & Node.DOCUMENT_POSITION_FOLLOWING : false);
      if (next) next.focus();
    }
  }

  // ---- end

  function finish() {
    const lang = state.now, w = work();
    w.finished_at = new Date().toISOString();
    w.here = null;
    state.now = null;
    save();
    const skipped = w.answers.filter((a) => a.status === "audio_error").length;
    $("end-text").textContent = `${nameOf(lang)}: ${w.answers.length - skipped} of ${trialsOf(lang).length} answered.`
      + (skipped ? ` ${skipped} did not play.` : "") + ` Your answers are in ${fileOf(lang)}, in your Downloads folder.`;
    $("download").onclick = () => download(lang);
    show("end");
    download(lang);
  }
  const fileOf = (lang) => `dictation-${lang}-${state.work[lang].session}.json`;
  function download(lang) {
    const w = state.work[lang], a = make("a");
    const result = {
      format: "dictation/1", build: M.build, language: lang, session: w.session, planned: trialsOf(lang).length,
      started_at: w.started_at, finished_at: w.finished_at || null, answers: w.answers,
    };
    a.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 1) + "\n"], { type: "application/json" }));
    a.download = fileOf(lang);
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }

  // ---- go

  if (!M) {
    problem("manifest.js is missing. Build the page with scripts/build_dictation.py; README.txt here has the command.");
    return;
  }
  load();
  $("play").onclick = play;
  $("save").onclick = submit;
  $("broken").onclick = () => done("audio_error");
  $("stop").onclick = () => { audio.pause(); start(); };
  $("again").onclick = start;
  $("note").oninput = () => { work().here.note = $("note").value; save(); };
  for (const mark of ["pace", "person"]) {
    for (const r of document.getElementsByName(mark)) r.onchange = () => { work().here[mark] = r.value; save(); };
  }
  audio.onpause = audio.onended = () => { playing = false; buttons(); }; // a phone call can stop the sound
  document.addEventListener("keydown", keys);
  if (state.now && M.sets[state.now] && state.work[state.now]) trial();
  else start();
})();
"""  # noqa: E501


if __name__ == "__main__":
    main()
