"""Build the public page (site/github-page/) from the repo's own records.

    uv run --no-sync python scripts/build_github_page.py                          the page, from saved records (free)
    uv run --no-sync python scripts/build_github_page.py --texts                  natural-speech texts of today's code (free)
    uv run --no-sync python scripts/build_github_page.py --clips before           as-written clips and read-backs
    uv run --no-sync python scripts/build_github_page.py --clips after --only ID  natural-speech clips and read-backs

The plan for the clips is out/github-page/CARD.md. They come through the cache: a second run costs nothing
(KIT_CACHE_MODE=replay, the default, never calls a vendor). To make them, set KIT_CACHE_MODE=record and
KIT_MAX_SPEND_INR. Any refusal stops the run.

Where a number comes from: the evaluation of 29 December is read from the two measures.json files (EVALS) at build time,
and a sentence that rests on a verdict is guarded by `must`. The earlier benchmark is read through the loaders of
bench_records.py, from the files of each run's report. A number that exists only in a written record is quoted through
`cite` or read with `found`, and both stop the build when the record no longer says it; `cite` skips a private record
that is not here. A result from fewer than ENOUGH values
is said in words, and a result of a person's listening has no count on the page. "Natural speech" is
style v3 of the code. style.css and page.js in the page's
folder are written by hand; index.html is written here.
"""

# ruff: noqa: E501  (the long lines are the page's prose)

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "out/natural-speech/lines.json"
MORE = ROOT / "out/github-page/lines.json"
AFTER = ROOT / "site/wording/clips"
PAIRS = ROOT / "out/github-page/pairs.json"
OUT = ROOT / "site/github-page"
PROVIDER, MODEL = "sarvam", "bulbul:v4-flash"
CEILING_INR = 15.0
FIELDS = ("id", "language", "kind", "case", "text", "shown", "provider", "model")


# ------------------------------------------------------------------------------------------------ the clips


def all_lines() -> list[dict]:
    """The first 32 lines, then the lines of round two."""
    first = [x | {"provider": PROVIDER, "model": MODEL} for x in json.loads(LINES.read_text("utf-8"))]
    return first + json.loads(MORE.read_text("utf-8"))


def read_pairs() -> dict[str, dict]:
    return {p["id"]: p for p in json.loads(PAIRS.read_text("utf-8"))["pairs"]} if PAIRS.exists() else {}


def write_pairs(pairs: dict[str, dict], recogniser: str = "sarvam:saaras:v4") -> None:
    record = {"recogniser": recogniser, "mode": "verbatim", "made": "2026-12-28", "pairs": [pairs[k] for k in sorted(pairs)]}
    PAIRS.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", "utf-8")


def say(text: str, language: str) -> str:
    """The text in natural speech, by today's code."""
    from natspeak.text.normalize import normalize

    return normalize(text, language, style="v3").text


def write_texts() -> None:
    """`said`: what natural speech makes of every line today. A clip of an older text is then refused by the page."""
    pairs = read_pairs()
    for x in all_lines():
        said = say(x["text"], x["language"])
        if said != pairs[x["id"]].get("said"):
            print(f"{x['id']}\n  was {pairs[x['id']].get('said')}\n  now {said}")
        pairs[x["id"]]["said"] = said
    write_pairs(pairs)


def make_clips(side: str, only: str | None) -> None:
    """One side of each pair: the clip, and one recogniser's reading of it. `before` is the text as written, `after`
    the saved natural-speech text. A natural-speech clip that the listener heard is used as it was, if its text is the same."""
    from build_check import to_mp3

    from natspeak.adapt.recognisers import stt_recogniser
    from natspeak.cache.store import CacheStore, cached_synth
    from natspeak.contracts import SynthRequest, SynthStatus
    from natspeak.cost.guard import CostGuard, estimate_inr
    from natspeak.providers.registry import get_provider

    saved = read_pairs()
    lines = [x for x in all_lines() if not only or re.fullmatch(only, x["id"])]
    heard_text = {x["id"]: x["sent"] for x in json.loads(LINES.read_text("utf-8"))}
    texts = {x["id"]: x["text"] if side == "before" else saved[x["id"]]["said"] for x in lines}
    speech = sum(estimate_inr(PROVIDER, MODEL, len(texts[x["id"]])) for x in lines if x["provider"] == PROVIDER)
    if speech > CEILING_INR / 2:
        raise SystemExit(f"the speech alone would cost INR {speech:.2f}, over half the card's ceiling")
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    before, listener = CostGuard.from_settings().totals(), stt_recogniser("sarvam")
    listener.transcriber.http.max_attempts = 1  # a refusal stops the run
    memory = Path("/dev/shm")
    with tempfile.TemporaryDirectory(prefix="va-page-", dir=memory if memory.is_dir() else None) as tmp:
        store = CacheStore()
        for x in lines:
            provider = get_provider(x["provider"], out_dir=tmp)
            provider.http.max_attempts = 1
            text, name = texts[x["id"]], f"clips/{x['id']}-{side}.mp3"
            req = SynthRequest(provider=x["provider"], model=x["model"], text=text, language=x["language"])
            got = cached_synth(provider, req, store)
            if got.status is not SynthStatus.ok or got.audio_path is None:
                raise SystemExit(f"{x['id']}: {got.status.value} {got.error_code}. Stopped.")
            if x["id"] not in SHOWN:
                pass  # its read-back is kept, its clip is not on the page
            elif side == "after" and heard_text.get(x["id"]) == text:
                (source,) = AFTER.glob(f"{x['id']}-*.mp3")
                shutil.copyfile(source, OUT / name)
            else:
                to_mp3(Path(got.audio_path), OUT / name)
            read_back = listener.transcribe(Path(got.audio_path), x["language"]).text
            saved[x["id"]] = saved.get(x["id"], {}) | {k: x[k] for k in FIELDS} | {
                side: {"clip": name, "text": text, "read_back": read_back}}
            write_pairs(saved, listener.name)
    after = CostGuard.from_settings().totals()
    print(f"{len(lines)} clips; ledger INR {before[0]:.2f} to {after[0]:.2f}; ElevenLabs characters "
          f"{before[1].get('elevenlabs', 0)} to {after[1].get('elevenlabs', 0)}")


# ------------------------------------------------------------------------------------------------ the records

BENCH = ROOT / "out/bench"
RUNS = (("test-sarvam-v4flash", "Sarvam", "current"), ("test-eleven-v4", "ElevenLabs", "current"),
        ("test-sarvam", "Sarvam", "older"), ("test-eleven-v3", "ElevenLabs", "older"))
LANGS = {"hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "en": "Indian English"}
FINDINGS, CARD, PLAN = "data/probe/findings.md", "out/bench/CARD.md", "docs/eval-plan.md"
EVALS = {"sarvam": "out/bench/evalset-v4flash-phone/report/measures.json", "eleven": "out/bench/evalset-eleven-v4-phone/report/measures.json"}
JUDGE_LOG, SARVAM_RESULT, ELEVEN_RESULT = ("out/bench/evalset-v4flash/JUDGE_LOG.md", "out/bench/evalset-v4flash/RESULT.md",
                                           "out/bench/evalset-eleven-v4/RESULT.md")
_plain = re.compile(r"[*`\s]+")


PRIVATE = {"DECISIONS.md", "HANDOFF.md"}  # working records that are not part of the repo


def absent(path: str) -> bool:
    """True, with one line said, for a private record that is not here: its check is then skipped."""
    if path not in PRIVATE or (ROOT / path).exists():
        return False
    print(f"not checked: {path} is a private record and is not here")
    return True


def cite(path: str, *needles: str) -> None:
    """Stop the build unless the record still says each of these (bold, code marks and line breaks aside)."""
    if absent(path):
        return
    text = _plain.sub(" ", (ROOT / path).read_text("utf-8"))
    for needle in needles:
        if _plain.sub(" ", needle) not in text:
            raise SystemExit(f"{path} no longer says {needle!r}: check the page's text against it")


def found(path: str, pattern: str) -> tuple[str, ...]:
    """The numbers that a written record gives where `pattern` stands. Stops the build if it is not there."""
    hit = re.search(pattern, _plain.sub(" ", (ROOT / path).read_text("utf-8")))
    if not hit:
        raise SystemExit(f"{path} no longer says {pattern!r}: check the page's text against it")
    return hit.groups()


def load() -> dict:
    """Every record the page's numbers come from."""
    import bench_records as records

    runs = {}
    for name, vendor, age in RUNS:
        run = records.load_run(BENCH / name)
        faults = {}
        for number, _, n, arms in records.fault_rows(run):
            faults.setdefault(number, (n, arms["level0"], arms["level1"]))
        runs[run["model"]] = dict(
            vendor=vendor, age=age, n=run["values"], faults=faults,
            heard={arm: run["cells"][run["main"], arm][0] for arm in ("level0", "level1", "redraw", "adaptive")},
            b=run["claims"][run["main"], "B"], a=run["claims"][run["main"], "A"])
    heard = {x["id"]: x["sent"] for x in json.loads(LINES.read_text("utf-8"))}
    old = [x["id"] for x in all_lines() if read_pairs()[x["id"]]["said"] != say(x["text"], x["language"])]
    if old:
        raise SystemExit(f"the wording code now says other words in {old}: run --texts, then make the clips it prints")
    evals = {k: json.loads((ROOT / path).read_text("utf-8")) for k, path in EVALS.items()}
    return dict(runs=runs, pairs=read_pairs(), heard=heard, evals=evals)


# --------------------------------------------------------------------------------------- the pairs that are shown

# line: (the insight, one plain sentence; what natural speech does; as written, in English; natural speech, in English).
# Read from the two read-backs in pairs.json. The choice follows the card of round two: a fault that can be heard,
# and each fault once a language.
SHOWN = {
    "hi-w2": ("₹1.5 lakh is read as “one point five lakh”", "Natural speech uses the one Hindi word for one and a half.",
              "<b>one point five lakh</b> rupees", "<b>one-and-a-half lakh</b> rupees"),
    "hi-w4": ("PM disappears", "Natural speech says “evening”.", "five forty", "five forty <b>in the evening</b>"),
    "hi-w6": ("The digits of a code switch to English", "Natural speech keeps them in Hindi, says “dash”, and says the code twice.",
              "C R N, then the digits <b>in English</b>", "C R N <b>dash</b>, then the digits in Hindi, said twice"),
    "x-hi-pin": ("A four-digit code is said as one number", "Natural speech says each digit, and says the code twice.",
                 "code <b>nineteen hundred eighty-four</b>", "code <b>one nine eight four</b>, said twice"),
    "mr-w1": ("Paise become a decimal, and “rupees” is said in English", "Natural speech says thirty-five paise, in Marathi.",
              "one thousand nine hundred forty-six <b>point three five “rupees”</b>",
              "one thousand nine hundred forty-six rupees <b>thirty-five paise</b>"),
    "mr-w2": ("₹6.25 lakh is read with “point”, and “rupees” in English", "Natural speech says six and a quarter lakh, in Marathi.",
              "<b>six point two five lakh “rupees”</b>", "<b>six-and-a-quarter lakh</b> rupees"),
    "mr-w4": ("AM disappears, and the clock word comes twice", "Natural speech says “morning”, and the clock word once.",
              "eleven <b>o’clock</b> twenty minutes <b>o’clock</b>", "eleven twenty <b>in the morning</b>"),
    "mr-w7": ("Marathi has its own word for a quarter more", "A difference of style, not a fault: “five point two five” is correct too.",
              "<b>five point two five</b> litres", "<b>five and a quarter</b> litres"),
    "gu-w1": ("Forty paise is read as “point four”, and “rupees” in English", "Natural speech says forty paise, in Gujarati.",
              "three thousand one hundred sixty-seven <b>point four “rupees”</b>",
              "three thousand one hundred sixty-seven rupees <b>forty paise</b>"),
    "gu-w6": ("The digits of a code switch to English", "Natural speech keeps them in Gujarati, says “dash”, and says the code twice.",
              "T K T, then the digits <b>in English</b>", "T K T <b>dash</b>, then the digits in Gujarati, said twice"),
    "gu-b13": ("The clock word comes twice", "Natural speech says it once.",
               "morning, eight <b>o’clock</b> fifty-five minutes <b>o’clock</b>", "eight fifty-five in the morning"),
    "x-gu-date": ("The month of this slash date is not named", "Only the order of two numbers tells 4 November from 11 April. Natural speech names the month.",
                  "<b>zero four by eleven by</b> two thousand twenty-seven", "<b>four November</b> two thousand twenty-seven"),
    "en-w1": ("Eighty-five paise is read as “point eight five”", "Natural speech says rupees and paise.",
              "… twenty nine <b>point eight five rupees</b>", "… twenty nine <b>rupees and eighty five paise</b>"),
    "en-w2": ("₹4.75 lakh is read as “four point seven five lakh”", "Natural speech says four and three quarter lakh.",
              "<b>four point seven five lakh</b> rupees", "<b>four and three quarter lakh</b> rupees"),
    "en-b14": ("6 July becomes June seventh", "In India the day comes first. Natural speech names the month.",
               "<b>June seventh</b>, twenty twenty-seven", "<b>sixth July</b> twenty twenty seven"),
    "x-en-pin": ("A four-digit code is said as one number", "Natural speech says each digit, and says the code twice.",
                 "<b>two thousand and ten</b>", "<b>two zero one zero</b>, said twice"),
}
# Lines whose as-written reading shows a fault, by the card's test. “Point” in a quantity is a matter of style.
FIRST_FAULTS = {f"{lang}-w{n}" for lang in ("hi", "mr", "gu") for n in (1, 2, 4, 6)} | {"en-w1", "en-w2"}
NEW_FAULTS = {"x-hi-pin", "x-mr-time", "x-gu-date", "x-gu-time", "x-en-pin", "en-b14", "en-b01", "hi-b16", "gu-b13"}


def written(text: str, shown: str) -> str:
    """The value as it stands in the text, with an ending that is written onto it."""
    start = text.index(shown)
    end = start + len(shown)
    while end < len(text) and not text[end].isspace() and text[end] not in ".,।":
        end += 1
    return text[start:end]


def spoken(text: str, shown: str, sent: str) -> str:
    """The words of `sent` that stand where `text` has its value: from the first word that differs to the words
    that follow the value. An ending written onto the value (`लाखांचे`) belongs to it."""
    a, b = text.split(), sent.split()
    start = next(i for i, (x, y) in enumerate(zip(a + [""], b, strict=False)) if x != y or shown.startswith(x))
    rest = text[text.index(shown) + len(shown):]
    tail = rest.split() if rest[:1].isspace() else rest.split()[1:]
    for size in range(len(tail), 0, -1):
        for at in range(start + 1, len(b) - size + 1):
            if b[at:at + size] == tail[-size:]:
                return " ".join(b[start:at])
    first = re.match(r".*?[.।](?=\s|$)", " ".join(b[start:]))
    return first.group(0).rstrip(".।")


def marked(text: str, part: str) -> str:
    if part not in text:
        raise SystemExit(f"{part!r} is not in {text!r}")
    return escape(text, quote=False).replace(escape(part, quote=False), f"<mark>{escape(part, quote=False)}</mark>")


# ------------------------------------------------------------------------------------------------ pieces of page

NUMBER = dict(enumerate("no one two three four five six seven eight nine ten eleven twelve".split()))
VENDOR = {"sarvam": "Sarvam", "elevenlabs": "ElevenLabs"}
MEASURED, EXPLORE = "Measured, by recognisers", "Seen in transcripts, exploratory"
LISTENING = "Listening checks by a person helped find the friction and choose the wording."
ENOUGH = 30  # with fewer values than this a result is said in words, never as a figure or a fraction


def table(caption: str, head: list[str], rows: list[list[str]], cls: str = "") -> str:
    cells = "".join(f'<th scope="col">{h}</th>' for h in head)
    body = "\n".join("<tr>" + f'<th scope="row">{r[0]}</th>' + "".join(
        f'<td data-label="{escape(re.sub("<.*?>", "", h))}"><div>{c}</div></td>' for h, c in zip(head[1:], r[1:], strict=True))
        + "</tr>" for r in rows)
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}"><table class="{cls}">'
            f"<caption>{caption}</caption><thead><tr>{cells}</tr></thead><tbody>\n{body}\n</tbody></table></div>")


def player(src: str, label: str) -> str:
    return f'<audio controls preload="none" src="{src}" aria-label="{escape(label)}"></audio>'


def view(name: str, title: str, lede: str, body: str) -> str:
    """One page-level tab."""
    return (f'<div class="view" id="{name}"><div class="wrap sec">\n<h1>{title}</h1>\n<p class="lede">{lede}</p>\n{body}\n</div></div>')


def more(label: str, body: str) -> str:
    return f'<details class="more"><summary>{label}</summary><div>{body}</div></details>'


def card(title: str, body: str, sub: str = "", name: str = "", cls: str = "", data: str = "") -> str:
    """One card, one insight: the heading says it, the body is the evidence."""
    return (f'<article class="card{" " + cls if cls else ""}"{f" id={chr(34)}{name}{chr(34)}" if name else ""}{" " + data if data else ""}>'
            f'<h2>{title}</h2>{f"<p class={chr(34)}sub{chr(34)}>{sub}</p>" if sub else ""}{body}</article>')


def grid(cards: list[str], cls: str = "") -> str:
    return f'<div class="cards{" " + cls if cls else ""}">\n' + "\n".join(cards) + "\n</div>"


def tabs(key: str, options: list[tuple[str, str]], label: str) -> str:
    """Small tabs inside a view. They show the elements of the same view whose data-<key> is the chosen one."""
    buttons = "".join(f'<button type="button" data-{key}="{k}">{v}</button>' for k, v in options)
    return f'<div class="toggle" data-tabs="{key}" aria-label="{label}" hidden>{buttons}</div>'


def language_tabs() -> str:
    return tabs("lang", [(k, v.replace("Indian ", "")) for k, v in LANGS.items()], "Language")


def fig(number: str, what: str, n: int) -> str:
    """A big figure, from `n` values. A small sample does not get one."""
    if n < ENOUGH:
        raise SystemExit(f"{number} ({what}) rests on {n} values: say it in words")
    return f'<p class="fig">{number}<small>{what}</small></p>'


def example(sent: str, said: str) -> str:
    """In the place of a figure: what was sent, and what came out."""
    return f'<p class="fig ex">{sent}<small>{said}</small></p>'


def how_often(entry: tuple) -> str:
    """A fault count in words, to stand before “of the …”."""
    n, (bad, *_), _ = entry
    share = bad / n
    return ("none" if not bad else "all" if bad == n else "most" if share > 0.6 else "about half" if share >= 0.4
            else "some" if share >= 0.2 else "a few")


def side(p: dict, which: str, gloss: str) -> str:
    before, lang, clip = which == "before", p["language"], p[which]
    if clip["text"] != (p["text"] if before else p["said"]):
        raise SystemExit(f"{p['id']}: the {which} clip says an older text. Make it again")
    part = written(p["text"], p["shown"]) if before else spoken(p["text"], p["shown"], p["said"])
    title = "As written" if before else "Natural speech"
    return f"""<div class="term {which}">
<p class="side-name">{title}</p>
<p class="line" lang="{lang}">{marked(clip["text"], part)}</p>
{player(clip["clip"], f"{title}: {p['case']}, {LANGS[lang[:2]]}, {p['shown']}")}
<p class="gloss">{gloss}</p>
</div>"""


def pair(p: dict) -> str:
    title, ours, before, after = SHOWN[p["id"]]
    lang = p["language"]
    wrote = "".join(f'<p><span class="side-name">{name}</span> <span lang="{lang}">{escape(p[k]["read_back"], quote=False)}</span></p>'
                    for k, name in (("before", "As written"), ("after", "Natural speech")))
    return card(title, f"""<p>{ours}</p>
<div class="streams">
{side(p, "before", before)}
{side(p, "after", after)}
</div>
{more("What the recogniser wrote", wrote)}""", f"{LANGS[lang[:2]]}, {VENDOR[p['provider']]} <code>{p['model']}</code>", p["id"], "pair",
                f'data-lang="{lang[:2]}"')


def dumbbells(rows: list[tuple[str, float, float]], low: int, high: int, second: str, alt: str, src: str) -> str:
    """Two percentages a row: as written (ring) and the other version (dot)."""
    out = []
    for name, a, b in rows:
        x, y = ((v - low) / (high - low) * 100 for v in (a, b))
        left = "right:calc({:.1f}% + 12px)"
        right = "left:calc({:.1f}% + 12px)"
        # Close together, the two figures go outside the dots, each on its own side.
        at, bt = (left.format(100 - x), right.format(y)) if a <= b else (right.format(x), left.format(100 - y))
        out.append(f'<div class="row"><div>{name}</div><div class="track">'
                   f'<i class="seg" style="left:{min(x, y):.1f}%;width:{abs(y - x):.1f}%"></i>'
                   f'<i class="pt a" style="left:{x:.1f}%"></i><i class="pt b" style="left:{y:.1f}%"></i>'
                   f'<span class="lab" style="{at}">{a:.1f}</span><span class="lab hi" style="{bt}">{b:.1f}</span></div></div>')
    return (f'<div class="legend"><span><i class="ring"></i>As written</span><span><i class="dot"></i>{second}</span></div>'
            f'<div class="db" role="img" aria-label="{alt}">{"".join(out)}</div><p class="src">{src} The scale runs from {low} to {high}.</p>')


def p_is(p: float) -> str:
    return "p &lt; 0.001" if p < 0.001 else f"p {p:.3f}" if p < 0.1 else f"p {p:.2f}"


# ------------------------------------------------------------------------------------------- the evaluation's figures
# A comparison in measures.json: `as_written` and `natural` hold the values not heard, `points` the difference between
# them with the interval `lo` to `hi`. Fewer points is better.

BETTER, WORSE, SAME = "fewer missed", "more missed", "no difference"
SPLIT = "Measured, by recognisers; one part of the run, for direction"
JUDGES = {"kaggle-judge:whisper": "Whisper", "kaggle-judge:indic": "IndicConformer", "gemini": "Gemini", "voxtral": "Voxtral"}


def outcome(c: dict) -> str:
    """The rule fixed before the run: better or worse only if the 95% interval leaves out zero."""
    return BETTER if c["hi"] < 0 else WORSE if c["lo"] > 0 else SAME


def must(c: dict, wanted: str, what: str) -> dict:
    if outcome(c) != wanted:
        raise SystemExit(f"{what}: the record now says {outcome(c)!r} and the page {wanted!r}. Rewrite the text")
    return c


def signed(x: float) -> str:
    text = f"{x:+.1f}"
    return "0.0" if float(text) == 0 else text


def pct(c: dict, version: str) -> str:
    return f"{c[version]['percent']:.1f}%"


def both(c: dict, joint: str = "and") -> str:
    return f"{pct(c, 'as_written')} {joint} {pct(c, 'natural')}"


def interval(c: dict) -> str:
    return f"{signed(c['points'])} points, 95% interval {signed(c['lo'])} to {signed(c['hi'])}"


def compared(caption: str, head: str, rows: list[tuple[str, dict]]) -> str:
    """Every number of some comparisons, one a row."""
    if any(c["n"] < ENOUGH for _, c in rows):
        raise SystemExit(f"{caption}: a row has too few values for a count")
    cells = [[name, f"{c['n']:,}", *(f"{c[v]['k']} <small>{pct(c, v)}</small>" for v in ("as_written", "natural")),
              f"<b>{outcome(c)}</b><br><small>{interval(c)}</small>"] for name, c in rows]
    return table(caption, [head, "Values", "Not heard, as written", "Not heard, natural speech", "Difference"], cells, "wide")


def split_chart(rows: list[tuple[str, dict]], alt: str) -> str:
    high = 10 * math.ceil(max(c[v]["percent"] for _, c in rows for v in ("as_written", "natural")) / 10)
    named = [(f"{name}<br><small>{SAME if outcome(c) == SAME else signed(c['points']) + ' points'}</small>", c["as_written"]["percent"], c["natural"]["percent"])
             for name, c in rows]
    return dumbbells(named, 0, high, "Natural speech", alt, "Values not heard, %, on a simulated phone line. Lower is better.")


CLOCK = ("time am_pm", "time am_pm_dot", "time clock_24")


def clock_times(e: dict) -> dict:
    """The times written with AM or PM or on the 24-hour clock, and what is left of the headline without them."""
    head, parts = e["headline"], [e["splits"]["written format"][k] for k in CLOCK]
    n = sum(c["n"] for c in parts)
    a, b = (sum(c[v]["k"] for c in parts) for v in ("as_written", "natural"))
    rest = (head["as_written"]["k"] - a, head["natural"]["k"] - b, head["n"] - n)
    share = (a - b) / (head["as_written"]["k"] - head["natural"]["k"])
    if not 0.4 <= share <= 0.6:
        raise SystemExit(f"clock times are now {share:.0%} of the gain, not about half: rewrite the card and the opening")
    left = found(JUDGE_LOG, r"without them {} to {} of {}, (\S+) \[([^,]+),([^\]]+)\]".format(*rest))
    return dict(n=n, as_written=a, natural=b, rest=rest, left=dict(zip(("points", "lo", "hi"), map(float, left), strict=True)))


# ------------------------------------------------------------------------------------------------- the sections


def opening(d: dict) -> str:
    runs, p, e = d["runs"], d["pairs"]["en-w1"], d["evals"]["sarvam"]
    v3, v4, e4 = (runs[m] for m in ("bulbul:v3", "bulbul:v4-flash", "eleven_v4"))
    head = must(e["headline"], BETTER, "the headline")
    must(d["evals"]["eleven"]["headline"], SAME, "the ElevenLabs run")
    clock_times(e)
    cite(FINDINGS, "| four-digit code (4) | 4 / 0 / 0 | 4 / 0 / 0 |", "| otp | 8 / 0 / 0 | 8 / 0 / 0 | 1 / 1 / 2 | 8 / 0 / 0 |",
         "12 of 12 times (6 per model) were read as hour and minute only")
    codes = {x["id"]: d["pairs"][x["id"]] for x in all_lines() if x["case"] in ("one-time password", "four-digit code")}
    if len(codes) != 6 or {k for k in codes if k in NEW_FAULTS} != {"x-hi-pin", "x-en-pin"}:
        raise SystemExit("the one-time password lines changed: rewrite the card about them")
    if [how_often(r["faults"]["1"]) for r in (v4, v3)] != ["all", "all"] or e4["faults"]["7"][1][0] != 6:
        raise SystemExit("the paise or slash-date counts changed: rewrite the four cards")
    why = [
        card("Paise are read as a decimal", example("₹4,729.85", "said “… point eight five rupees”")
             + '<p>In every amount with paise in our earlier benchmark, on both Sarvam models. <a href="#f-money">More</a></p>'),
        card("AM and PM are dropped", example("6:30 PM", "said “six thirty”")
             + '<p>In every short Hindi, Marathi and Gujarati test sentence, on both Sarvam models. <a href="#f-ampm">More</a></p>'),
        card("A date turns into another day", example("09/01/2027", "said “September first”")
             + '<p>In India it is 9 January. ElevenLabs <code>eleven_v4</code> did this with every English slash date in our earlier benchmark. <a href="#f-dates">More</a></p>'),
        card("Six-digit passwords hold up, four-digit codes do not always", example("1984", "said “nineteen hundred eighty-four”")
             + '<p>On Sarvam <code>bulbul:v4-flash</code>. <a href="#x-hi-pin">Hear it</a></p>'
             + more("The good news", "<p>Both current models read every six-digit one-time password in these probes digit by digit. <code>bulbul:v4-flash</code> also read the codes 3663 and 1972 that way. "
                    "It said 1984 and 2010 as one number, perhaps because they look like years.</p>")),
    ]
    terms = """<dl class="terms">
<div><dt>As written</dt><dd>The text exactly as an application holds it, with digits and symbols, sent to the speech API untouched.</dd></div>
<div><dt>Natural speech</dt><dd>The same text with every value written out in words before it is sent, by this project’s wording rules, one for each kind of value. The name is the aim: whether it sounds natural to a caller was not tested.</dd></div>
<div><dt>Recogniser</dt><dd>A speech-to-text model that writes down what it hears in a clip.</dd></div>
<div><dt>Heard</dt><dd>At least two of three recognisers wrote the value correctly.</dd></div>
</dl>"""
    return f"""<div class="view" id="overview"><div class="wrap sec hero">
<div class="hero-grid">
<div>
<h1>Send a speech API {p['shown']} and it may say “point eight five rupees”</h1>
<p>Applications hold amounts, dates, times, phone numbers and codes as digits, and leave the speech API to decide how to say them. We tested what four
speech models do with them in Hindi, Marathi, Gujarati and Indian English, and what changes when each value is written out in words first.</p>
<p>On Sarvam’s current model, <code>bulbul:v4-flash</code>, <mark>the values that did not get through fell from {both(head, "to")}</mark> with natural speech, our set of wording rules
(measured by recognisers on a simulated phone line, {head["n"]:,} values each way). About half of that gain is from clock times such as 8:45 PM and 19:20.
A smaller run on ElevenLabs <code>eleven_v4</code> showed <mark>no difference</mark>.</p>
<p class="ctas"><a class="btn main" href="#listen">Hear the difference</a><a class="btn" href="#measured">See the numbers</a></p>
</div>
<div>
{tabs("side", [("before", "As written"), ("after", "Natural speech")], "Which text is sent")}
<div class="hear" data-side="before"><p class="side-name">As written</p><p class="big">Your electricity bill is <mark>{p['shown']}</mark>.</p>
{player(p['before']['clip'], 'As written, Indian English, ' + p['shown'])}
<p>What a speech recogniser wrote: “… seven hundred and twenty nine <b>point eight five rupees</b>”</p></div>
<div class="hear" data-side="after"><p class="side-name">Natural speech</p><p class="big">Your electricity bill is <mark>{spoken(p['text'], p['shown'], p['said'])}</mark>.</p>
{player(p['after']['clip'], 'Natural speech, Indian English, ' + p['shown'])}
<p>What a speech recogniser wrote: “… seven hundred and twenty nine <b>rupees and eighty five paise</b>”</p></div>
<p class="src">“Natural speech” is this project’s set of wording rules. {VENDOR[p['provider']]} <code>{p['model']}</code>, clean audio (no phone line), one take each, 27 and 28 December 2026.
All names and values on this page are invented.</p>
</div>
</div>
<div id="why" class="block"><h2 class="h">Why this</h2>
<p>Voice agents are spreading in customer service and in accessibility features. What a caller needs from them is often a one-time password or a numeric detail. That core is
not reliable enough to use unchecked: amounts, dates, times and some codes come out wrong or odd. A caller can guess a missing word from the sentence. Nobody can guess a missing digit.</p></div>
{grid(why, "four")}
<p class="src">These four come from small probes, not measurements: they show that a fault happens, not how often. {LISTENING}</p>
{more("Four terms used on these pages", terms)}
</div></div>"""


def listen(d: dict) -> str:
    lines = all_lines()
    missing = [k for k in SHOWN if "after" not in d["pairs"][k]]
    if missing:
        raise SystemExit(f"no natural-speech clip yet: {missing}")
    first, new = ({x["id"] for x in lines if (x["id"] in d["heard"]) is known} for known in (True, False))
    if not FIRST_FAULTS <= first or not NEW_FAULTS <= new or "hi-b16" in SHOWN or set(SHOWN) - FIRST_FAULTS - NEW_FAULTS != {"mr-w7"}:
        raise SystemExit("the lines changed: rewrite how the pairs were chosen")
    chosen = """<p>We wrote call lines for each kind of value in each language, then added more aimed at known faults. Lines that showed no fault as written were dropped, among them the
six-digit one-time passwords and the phone numbers. Where several lines showed the same fault, some were left out as repeats. One more was left out because its wording was still being changed. The Marathi quarter shows
a difference of style, not a fault. So these are examples, and say nothing about how often a fault happens.</p>
<p>Each clip is one take. None was made again to sound better or worse. The as-written ElevenLabs clips are from the benchmark of 24 December. The transcripts are one reading by one recogniser
(Sarvam <code>saaras:v4</code>, verbatim), and it can be wrong.</p>"""
    return view("listen", "Before/After", f"""The same call line twice, same model and voice. These {len(SHOWN)} pairs were chosen because the difference is easy to hear. How often
values got through is in <a href="#measured">the numbers</a>.""",
                language_tabs() + grid([pair(d["pairs"][k]) for k in SHOWN], "two") + more("How these pairs were chosen", chosen))


def not_heard(d: dict) -> str:
    """Numbers, first tab: did the value get through?"""
    e, small = d["evals"]["sarvam"], d["evals"]["eleven"]
    head, soft, splits, small_head = e["headline"], e["names_and_addresses"], e["splits"], small["headline"]
    if head["result"] != "natural speech is better":
        raise SystemExit("the headline's verdict changed: rewrite the numbers")
    must(head, BETTER, "the headline"), must(soft, SAME, "names and addresses")
    must(small_head, SAME, "the ElevenLabs run")

    kinds = {"time": "Times", "date": "Dates", "phone": "Phone numbers", "code": "Codes", "quantity": "Quantities", "amount": "Amounts"}
    for k in kinds:
        must(splits["kind"][k], BETTER if k in ("time", "date", "phone") else SAME, kinds[k])
    code = splits["kind"]["code"]
    if set(splits["kind"]) != set(kinds) or signed(code["hi"]) != "0.0" or code["points"] >= 0:
        raise SystemExit("the kinds changed: rewrite the card about them")
    by_kind = [(name, splits["kind"][k]) for k, name in kinds.items()]
    cite(PLAN, "Whether a gain comes from the wording or from saying a number twice")

    by_language = [(name, must(splits["language"][k + "-IN"], BETTER, name)) for k, name in LANGS.items()]
    if any(max(by_language, key=lambda x: x[1][v]["percent"])[0] != "Gujarati" for v in ("as_written", "natural")):
        raise SystemExit("Gujarati no longer has the most misses in both versions: rewrite the card")
    gu = splits["language"]["gu-IN"]

    t = clock_times(e)
    if t["as_written"] / t["n"] < 0.8 or t["natural"] / t["n"] > 0.2:
        raise SystemExit("clock times are no longer mostly missed as written and mostly heard in natural speech: rewrite the card")
    a, b, n = t["rest"]
    must(t["left"], BETTER, "the gain without clock times")
    refused = dict(zip(("points", "lo", "hi"), map(float, found(JUDGE_LOG, r"written 1950 are rejected by the matcher \(\d+ values, (\S+) \[([^,]+),([^\]]+)\] if accepted\)")), strict=True))
    must(refused, BETTER, "the gain with 1950 accepted")
    lost = e["faults"]["faults"]["AM, PM or part of day lost"]
    where = {x["line"].split("-")[1] for x in e["faults"]["examples"] if x["fault"] == "AM, PM or part of day lost"}
    if lost["level1"]["primary"] or where != {"hi", "mr", "gu"} or not any(
            x["value"] == "19:20" and x["fault"] == "AM, PM or part of day lost" for x in e["faults"]["examples"]):
        raise SystemExit("the times with a lost half of the day changed: rewrite the card")

    (least,) = found(ELEVEN_RESULT, r"could only have shown a change of about (\d+) points")
    cite(ELEVEN_RESULT, "3 January 2024 was said as March 1", "So this may be the judge and not the voice")
    swapped = small["faults"]["faults"]["day and month swapped"]
    if not swapped["level0"]["primary"] or swapped["level1"]["primary"]:
        raise SystemExit("the swapped dates on ElevenLabs changed: rewrite the card")

    ear = must(small["line_conditions"]["phone"]["judges"]["kaggle-judge:whisper"], WORSE, "Whisper alone on ElevenLabs")
    gujarati = small["splits"]["kind and language"]["amount gu-IN"]
    if gujarati["natural"]["k"] <= gujarati["as_written"]["k"]:
        raise SystemExit("Gujarati amounts on ElevenLabs changed: rewrite the card")

    slow, *faster = (splits["speed"][k] for k in ("0.7", "1.0", "1.3"))
    must(slow, SAME, "speed 0.7")
    for c in faster:
        must(c, BETTER, "speed 1.0 and 1.3")
    cite(JUDGE_LOG, "IndicConformer drops the start of long clips", "so speed 0.7 is not a clean reading")

    alone = e["line_conditions"]["phone"]["judges"]
    whisper = must(alone["kaggle-judge:whisper"], SAME, "Whisper alone")
    for k in ("kaggle-judge:indic", "gemini", "voxtral"):
        must(alone[k], BETTER, f"{JUDGES[k]} alone")
    if len(splits["voice"]) != 4 or any(outcome(c) != BETTER for c in splits["voice"].values()):
        raise SystemExit("not every voice gained: rewrite how it was measured")
    (thin,) = found(SARVAM_RESULT, rf"(\d+) of the {head['natural']['k']} misses in natural speech were written by one judge")

    cards = [
        card("Natural speech got more values across", fig(f"{both(head, '→')}", f"of {head['n']:,} values did not get through, as written and in natural speech", head["n"])
             + bars(head) + f"<p>The difference is {interval(head)}. It covers the six kinds of value with digits, on Sarvam <code>bulbul:v4-flash</code>.</p>"
             + more("How to read this", f"""<p>Natural speech missed {head['natural']['k']} values and the text as written {head['as_written']['k']}. This measure and its rule were fixed before the run: a version is better only if the
interval leaves out zero. Otherwise the page says “no difference”. The interval resamples whole sentences ({head['units']} different ones), because lines made from one sentence tend to fail together.</p>"""),
             MEASURED, "m-headline", "wide-card"),
        card("About half of the gain is clock times", fig(f"{t['as_written']} → {t['natural']}", f"of {t['n']} times not heard, written like 8:45 PM or 19:20", t["n"])
             + "<p>As written, in Hindi, Marathi and Gujarati, the voice drops AM and PM and says 19:20 as “seven twenty”. Natural speech says the part of the day.</p>"
             + more("Without these times", f"<p>The gain is smaller but still there: {a} values missed as written and {b} in natural speech, of {n:,}. The difference is {interval(t['left'])}.</p>"
                    f"<p>The recognisers show the half of the day missing in {lost['level0']['primary']} of {lost['level0']['n']} times as written, all in Hindi, Marathi and Gujarati, and in none in natural speech.</p>"
                    f"<p>The scorer is unfair to a few English times as written: “nineteen fifty” comes back as 1950 and is refused. With those counted as heard, the whole gain is {interval(refused)}.</p>"),
             "Exploratory, counted after seeing the result", "m-clock"),
        card("Times, dates and phone numbers gained. Amounts, quantities and codes did not", split_chart(by_kind, "Values not heard for each kind, in both versions. The table in this card has every number.")
             + "<p>Natural speech did not help amounts or quantities. Codes came close, but the interval reaches zero.</p>"
             + more("Every number", compared("Values not heard, by kind", "Kind", by_kind)
                    + "<p>Natural speech also says phone numbers and codes twice. This run cannot tell whether a gain there is from the words or from the second saying.</p>"),
             SPLIT, "m-kinds", "wide-card"),
        card("Names and addresses did not change", fig(both(soft), f"of {soft['n']} not heard, as written and in natural speech", soft["n"])
             + f"<p>No difference: {interval(soft)}. Natural speech does not change how a name is written.</p>", MEASURED, "m-names"),
        card("All four languages gained", split_chart(by_language, "Values not heard in each language, in both versions. The table in this card has every number.")
             + f"<p>Gujarati is the weakest in both versions. Even in natural speech, {pct(gu, 'natural')} of its values did not get through.</p>"
             + more("Every number", compared("Values not heard, by language", "Language", by_language)
                    + "<p>Each language has its own sentences, and English has another recogniser. So this shows the gain inside a language, and does not rank them.</p>"),
             SPLIT, "m-languages", "wide-card"),
        card("A second vendor showed no difference", fig(both(small_head), f"of {small_head['n']} values not heard on ElevenLabs <code>eleven_v4</code>, as written and in natural speech", small_head["n"])
             + f"<p>A small run with one voice. It could only have shown a change of about {least} points.</p>"
             + more("What else it showed", f"<p>The difference is {interval(small_head)}.</p><p>One case is clear, on very few dates: the model says English dates such as 03/01/2024 month first, as March 1. Natural speech names the month, and no date was swapped.</p>"
                    "<p>More Gujarati amounts were missed in natural speech. They are few, and the fault may be the recogniser’s.</p>"
                    f"<p>By Whisper alone natural speech did worse here: {both(ear)} of {ear['n']} values missed, {interval(ear)}.</p>"),
             MEASURED, "m-second"),
        card("At the slowest speed there was no difference", fig(both(slow), f"of {slow['n']} values not heard at speed 0.7, as written and in natural speech", slow["n"])
             + "<p>At speeds 1.0 and 1.3 natural speech missed fewer.</p>"
             + more("Every number", compared("Values not heard, by speed", "Speed", list(zip(("0.7", "1.0", "1.3"), (slow, *faster), strict=True)))
                    + "<p>Speed 0.7 is not a clean reading. One recogniser, IndicConformer, loses the start of long clips, and natural speech at a slow speed makes the longest ones.</p>"),
             SPLIT, "m-speed"),
        other_lines(e),
    ]
    how = f"""<p><b>The run.</b> 29 December 2026: {e['lines']} call lines in four languages, each said as written and in natural speech. Four Sarvam voices, all of which gained, at speeds 0.7, 1.0 and 1.3. One take a clip, through a
simulated phone line. ElevenLabs said a quarter of the lines, in one voice.</p>
<p><b>Heard.</b> Two of three recognisers wrote the value: Whisper, Gemini and IndicConformer, with Voxtral in place of IndicConformer in English. A time needs its half of the day and a date its month.</p>
<p><b>Recognisers are not callers.</b> No person listened to these clips. The recognisers’ own mistakes are in every count. Of the {head['natural']['k']} misses in natural speech, {thin} were written correctly by one of the three.</p>
<p><b>One recogniser alone sees no gain.</b> By Whisper alone, {both(whisper)} of {whisper['n']:,} values were missed: {interval(whisper)}. The other three each show a gain.</p>
<p><b>What it cannot show.</b> The gain rests on one model of one vendor. The lines and values are invented, and there were no real calls. Whether a caller can write the value down was not tested.</p>"""
    return grid([c for c in cards if c]) + more("How it was measured, and what it cannot show", how)


def bars(c: dict) -> str:
    """The headline as two bars from zero."""
    high = 10 * math.ceil(max(c[v]["percent"] for v in ("as_written", "natural")) / 10)
    row = "".join(f'<div class="{cls}"><span>{name}</span><i style="width:{c[v]["percent"] / high * 100:.1f}%"></i></div>'
                  for v, name, cls in (("as_written", "As written", "a"), ("natural", "Natural speech", "b")))
    return f'<div class="bars" role="img" aria-label="Values not heard: {pct(c, "as_written")} as written, {pct(c, "natural")} in natural speech">{row}</div>'


def other_lines(e: dict) -> str:
    """A card for the clean and the bad phone line, once they are scored. The free recognisers heard them, each on its own."""
    lines = {k: c for k, c in e["line_conditions"].items() if k in ("wideband", "phone", "phone_bad") and c.get("available") is not False}
    if not {"wideband", "phone_bad"} & set(lines):
        return ""
    cite(PLAN, "bad phone (street noise at 5 dB, 3 % of packets lost)", "Clean and bad phone use only the free judges, each shown on its own")
    names = {"wideband": "Clean audio", "phone": "Phone line", "phone_bad": "Bad phone line"}
    rows = [(f"{names[k]}<br><small>{JUDGES[j]}</small>", lines[k]["judges"][j]) for k in names if k in lines
            for j in ("kaggle-judge:whisper", "kaggle-judge:indic") if j in lines[k]["judges"]]
    return card("Other lines, one recogniser at a time", compared("Values not heard by one recogniser alone", "Line", rows)
                + "<p>A single recogniser misses more than two of three do, so compare these rows with each other and not with the headline. The bad line has street noise and loses some of the sound."
                " IndicConformer does not hear English.</p>", SPLIT, "m-lines", "wide-card")


# Every written format of the evaluation set, by kind: (what it is, its format tags, the languages of the examples).
# A row of several tags is a group. The groups were chosen after the result was known, and the page says so.
SET = "data/evalset"
RANGE = "Both ends of a range"
FORMATS = {
    "time": [("AM or PM, or a 24-hour clock", ("am_pm", "clock_24", "am_pm_dot"), ""), ("The part of the day is already there", ("day_part",), "en hi"),
             ("On the hour", ("whole_hour",), "en hi"), (RANGE, ("range_low", "range_high"), "")],
    "date": [("Slashes", ("slash",), ""), ("Day, month and year, with the month as a word", ("day_month_year",), ""), ("Day and month, with the month as a word", ("day_month",), ""),
             ("Dashes", ("dash",), ""), ("Short month", ("short_month",), ""), (RANGE, ("range_low", "range_high"), ""), ("Month first, or 5th", ("month_first", "ordinal"), "")],
    "amount": [("Round", ("round",), ""), ("Not round", ("plain",), ""), ("With paise", ("paise",), ""), ("Decimal lakh or crore", ("scale_lakh", "scale_crore"), ""),
               ("A lakh or more, in digits", ("lakh_digits", "crore_digits"), ""), (RANGE, ("range_low", "range_high"), ""), ("Rs., /- or no comma", ("rs", "slash_dash", "no_comma"), "")],
    "phone": [("Five and five", ("5_5",), ""), ("No gaps", ("solid",), ""), ("Three, three, four", ("3_3_4",), ""), ("With +91", ("plus_91",), ""), ("Four, three, three", ("4_3_3",), ""),
              ("Toll-free", ("toll_free",), ""), ("Hyphen", ("hyphen",), ""), ("Landline", ("landline",), "")],
    "code": [("Letters and digits", ("hyphens_2", "prefix_digits", "mixed_9", "hyphens_4", "prefix_hyphen", "mixed_6"), ""), ("Number plates", ("plate_spaces", "plate_solid", "plate_hyphens"), ""),
             ("Six digits", ("digits_6",), ""), ("Four digits, or three and three", ("digits_4", "digits_3_3", "last_four"), ""),
             ("Ten to fourteen digits", ("long_10", "long_groups", "long_12", "long_14"), "")],
    "quantity": [("Whole numbers", ("whole",), ""), ("Halves and quarters", ("half_quarter",), ""), ("Other decimals", ("decimal",), ""), (RANGE, ("range_low", "range_high"), ""),
                 ("Thousands with a comma", ("whole_comma",), ""), ("Decimal with a word for thousand", ("scale",), "")],
}


def written_formats(e: dict) -> dict[str, list[tuple[str, str]]]:
    """For each format tag of the set, its values as they stand in the lines: (language, text). A range is shown whole."""
    seen: dict[str, list[tuple[str, str]]] = {}
    for lang in ("en", "hi", "mr", "gu"):
        for x in map(json.loads, (ROOT / SET / f"{lang}.jsonl").read_text("utf-8").splitlines()):
            for i, kind, name in re.findall(r"(\d+):(\w+):(\w+)", " ".join(t for t in x["tags"] if re.fullmatch(r"\d+:\w+:\w+", t))):
                span = x["spans"][int(i)]
                end = x["spans"][int(i) + 1]["char_end"] if name == "range_low" else span["char_end"]
                seen.setdefault(f"{kind} {name}", []).append((x["language"], x["text"][span["char_start"]:end]))
    record = e["splits"]["written format"]
    if {k: len(v) for k, v in seen.items() if k in record} != {k: c["n"] for k, c in record.items()}:
        raise SystemExit(f"{SET} and the evaluation no longer hold the same formats")
    if {f"{kind} {t}" for kind, rows in FORMATS.items() for _, tags, _ in rows for t in tags} != set(record):
        raise SystemExit("the evaluation's written formats changed: rewrite FORMATS")
    return seen


def grouped(e: dict, kind: str, tags: tuple[str, ...]) -> dict:
    """One format, or several added up. A group has no interval: it is better or worse only if each of its parts is."""
    parts = [e["splits"]["written format"][f"{kind} {t}"] for t in tags]
    if len(parts) == 1:
        return dict(n=parts[0]["n"], a=parts[0]["as_written"]["k"], b=parts[0]["natural"]["k"], said=outcome(parts[0]), of=parts[0])
    each = {outcome(c) for c in parts}
    return dict(n=sum(c["n"] for c in parts), a=sum(c["as_written"]["k"] for c in parts), b=sum(c["natural"]["k"] for c in parts),
                said=each.pop() if len(each) == 1 and each != {SAME} else None, of=None)


def format_table(e: dict, kind: str, seen: dict) -> str:
    rows = []
    for label, tags, langs in FORMATS[kind]:
        g, shown = grouped(e, kind, tags), []
        for t in tags[:1] if "range_low" in tags else tags[:3]:
            values = seen[f"{kind} {t}"]
            for lang in langs.split() or [""]:
                of = [v for v in values if v[0].startswith(lang)]
                # Of the phone numbers, the one that looks most made up.
                shown.append(min(of, key=lambda v: len(set(v[1]))) if kind == "phone" else of[0])
        eg = "<br>".join(f'<span lang="{lang}">{escape(text)}</span>' for lang, text in shown)
        if g["n"] < ENOUGH:
            cells = [*(how_often((g["n"], (k,), None)) for k in (g["a"], g["b"])), "<small>few values</small>"]
        else:
            note = (f"<b>{g['said']}</b><br><small>{interval(g['of'])}</small>" if g["of"] else f"<b>{g['said']}</b><br><small>in each format</small>" if g["said"]
                    else "<small>a group, no interval</small>")
            cells = [*(f"<b>{k}</b> <small>{100 * k / g['n']:.1f}%</small>" for k in (g["a"], g["b"])), note]
        rows.append([f"{eg}<br><small>{label}</small>", str(g["n"]), *cells])
    return table("Values not heard, by written format", ["Written like", "Values", "As written", "Natural speech", "Difference"], rows, "wide")


def by_format(d: dict) -> str:
    """Numbers, second tab: which ways of writing a value fail."""
    e = d["evals"]["sarvam"]
    seen, kinds = written_formats(e), e["splits"]["kind"]
    row = {(kind, label): grouped(e, kind, tags) for kind, rows in FORMATS.items() for label, tags, _ in rows}
    for kind in FORMATS:
        if [sum(g[k] for (of, _), g in row.items() if of == kind) for k in "nab"] != [kinds[kind]["n"], kinds[kind]["as_written"]["k"], kinds[kind]["natural"]["k"]]:
            raise SystemExit(f"the formats of {kind} do not add up to the kind")

    def hold(true: bool, kind: str) -> None:
        if not true:
            raise SystemExit(f"the formats of {kind} no longer say what the title of the card says: rewrite it")

    rate = lambda kind, label, k: row[kind, label][k] / row[kind, label]["n"]  # noqa: E731
    single = lambda kind: [c for name, c in e["splits"]["written format"].items() if name.split()[0] == kind]  # noqa: E731
    clock, named = row["time", FORMATS["time"][0][0]], row["time", FORMATS["time"][1][0]]
    english = {x["id"]: x["tags"] for x in map(json.loads, (ROOT / SET / "en.jsonl").read_text("utf-8").splitlines())}
    missed = [t for x in e["faults"]["examples"] if x["version"] == "level0" and x["kind"] == "time" for t in english.get(x["line"], ()) if "time:" in t]
    hold(clock["a"] / clock["n"] > 0.85 and clock["said"] == BETTER and named["said"] == SAME and named["a"] < named["b"]
         and bool(missed) and not any(t.endswith("time:day_part") for t in missed), "time")
    words = [row["date", FORMATS["date"][i][0]] for i in (1, 2, 4, 6)]
    figures = [row["date", FORMATS["date"][i][0]] for i in (0, 3)]
    share = lambda rows: sum(g["a"] for g in rows) / sum(g["n"] for g in rows)  # noqa: E731
    hold(share(figures) > 2 * share(words) and [g["said"] for g in figures] == [SAME, BETTER], "date")
    cite(SARVAM_RESULT, "`06/07/2027` is said \"six by seven by 2027\", so no month is named")
    round_ = row["amount", "Round"]
    hold(all(c["hi"] >= 0 for c in single("amount")) and round_["said"] == SAME and round_["a"] < round_["b"]
         and rate("amount", "With paise", "a") == max(rate("amount", label, "a") for label, *_ in FORMATS["amount"]), "amount")
    toll = row["phone", "Toll-free"]
    hold(outcome(kinds["phone"]) == BETTER and all(outcome(c) == SAME for c in single("phone")) and toll["a"] == 0 < toll["b"], "phone")
    plates, digits = row["code", "Number plates"], [row["code", label] for label, *_ in FORMATS["code"][2:]]
    hold(min(rate("code", "Letters and digits", "a"), rate("code", "Number plates", "a")) > 3 * share(digits) and plates["b"] >= plates["a"]
         and rate("code", "Letters and digits", "b") < rate("code", "Letters and digits", "a"), "code")
    whole = row["quantity", "Whole numbers"]
    hold(whole["said"] == SAME and max(whole["a"], whole["b"]) / whole["n"] < 0.1 and whole["a"] < whole["b"] and rate("quantity", RANGE, "a") > 0.3 > rate("quantity", RANGE, "b"), "quantity")

    pm, day = seen["time am_pm"][0][1], seen["time clock_24"][0][1]
    texts = {
        "time": (f"A time like {pm} or {day} is almost never heard as written",
                 f"<p>That is {pm} inside a Hindi, Marathi or Gujarati sentence. In English, {seen['time day_part'][0][1]} got through, and it is in the second row. Where the part of the day is already written, natural speech missed a few more: no difference.</p>"
                 "<p>The scorer refuses a few English 24-hour times unfairly. <a href=\"#m-clock\">More</a></p>"),
        "date": ("Dates in figures are missed more often than dates with the month as a word",
                 "<p>In Gujarati, 06/07/2027 is said as “six by seven by 2027”, so no month is named. Natural speech names it. It got more of the dates with dashes across, on few values. For slashes the interval includes zero: no difference.</p>"),
        "amount": ("No way of writing an amount gained",
                   "<p>Amounts with paise are missed most as written. Round amounts were missed more often in natural speech, but the interval includes zero: no difference.</p>"),
        "phone": ("Phone numbers gained as a whole, no single format on its own",
                  "<p>Each format has too few numbers to settle it. Toll-free numbers went the other way: all were heard as written, and a few were missed in natural speech.</p>"),
        "code": ("Codes with letters are missed more than codes of digits alone",
                 "<p>Natural speech missed fewer of the mixed codes, but not of the number plates. These groups have no interval, so read this as a direction only.</p>"),
        "quantity": ("Whole numbers get through either way, ranges less so",
                     "<p>Natural speech missed a few more whole numbers: no difference. It missed fewer ends of ranges, on few values.</p>"),
    }
    cards = [card(title, format_table(e, kind, seen) + text, f"{kinds[kind]['n']} values. Measured, by recognisers; grouped after seeing the result, so exploratory", f"w-{kind}")
             for kind, (title, text) in texts.items()]
    return ('<p>How many values were not heard, for each way of writing them, on Sarvam <code>bulbul:v4-flash</code> and a simulated phone line. The examples are from the test lines, and all are invented.</p>'
            f'<p class="src">A format with fewer than {ENOUGH} values is in words: “a few” is under a fifth, “some” under two fifths, “about half” up to three fifths, “most” is more.</p>' + grid(cards, "two"))


def rule_result(e: dict, title: str) -> str:
    """Under a rule of natural speech: what the evaluation measured for its formats, if it had enough of them."""
    f, k = e["splits"]["written format"], e["splits"]["kind"]
    clock = grouped(e, "time", FORMATS["time"][0][1])
    if clock["said"] != BETTER:
        raise SystemExit("clock times no longer gain in each format: rewrite the line under the rule")
    results = {
        "Paise are a number, never “point”": ("amount", [("amounts with paise", f["amount paise"])]),
        "Halves and quarters are words, at every size": ("amount", [("round amounts, some of which take these words", f["amount round"])]),
        "The month is always said by name": ("date", [("dates with slashes", f["date slash"])]),
        "The part of the day is a word": ("time", [("times with AM or PM or a 24-hour clock (grouped after seeing the result)", clock), ("times that already name it", f["time day_part"])]),
        "A phone number is said digit by digit, twice": ("phone", [("phone numbers", k["phone"])]),
        "A code is spelt, its hyphen is “dash”, and it is said twice": ("code", [("codes", k["code"])]),
    }
    if title not in results:
        return ""
    kind, rows = results[title]
    said = []
    for name, c in rows:
        if c["n"] < ENOUGH:
            raise SystemExit(f"{name}: too few values for a count under the rule")
        a, b, verdict = (c["a"], c["b"], c["said"]) if "said" in c else (c["as_written"]["k"], c["natural"]["k"], outcome(c))
        said.append(f"{a} as written and {b} in natural speech, of {c['n']} {name}: {verdict}.")
    return f'<p class="src">Measured, not heard: {" ".join(said)} <a href="#w-{kind}">By format</a></p>'


def how_said(d: dict) -> str:
    """Numbers, third tab: the value got through, but how was it said, and at what cost?"""
    e = d["evals"]["sarvam"]
    forms, long = e["friction"]["forms"], e["friction"]["length"]["every line"]
    names = (('"point" in rupees', "“Point” in rupees", "“… point eight five rupees”; amounts with a decimal"),
             ("clock word said twice", "Clock word said twice", "times not on the hour, not in English"),
             ('English "rupees"', "English “rupees”", "in Hindi, Marathi and Gujarati amounts"))
    rows = []
    for key, name, where in names:
        cells = [forms[key][v] for v in ("level0", "level1")]
        if min(c["n"] for c in cells) < ENOUGH or cells[0]["fault"] / cells[0]["n"] < 0.3 or cells[1]["fault"] > 1:
            raise SystemExit(f"{name}: no longer common as written and almost gone in natural speech. Rewrite the card")
        rows.append([f"{name}<br><small>{where}</small>", *(f"<b>{c['fault']}</b> of {c['n']}" + (f"<br><small>and {c['one judge']} by one recogniser</small>" if c["one judge"] else "") for c in cells)])
    if not 1.9 <= long["words_ratio"] <= 2.1:
        raise SystemExit("natural speech no longer has about twice the words: rewrite the card about length")
    return grid([
        card("Three odd readings almost disappear", table("Values that were heard, and how many of them had the fault", ["Fault", "As written", "Natural speech"], rows)
             + "<p>These values got through, so the score does not show the fault. A caller still has to work the value out.</p>"
             + more("How they were counted", "<p>A fault counts when two recognisers show it. Where only one can show it, it is counted apart. Some transcripts write figures, which hides how a number was said, so the true counts may be higher.</p>"
                    "<p>The two versions have different totals because each counts only the values heard in that version.</p>"),
             EXPLORE, "m-form", "wide-card"),
        card("The cost is length", fig(f"{long['seconds_ratio']:.2f} times", f"as long: the median of {long['n']} lines", long["n"])
             + f"<p>A line has twice the words. On average it takes {long['seconds_natural']:.1f} seconds, against {long['seconds_as_written']:.1f} as written.</p>"
             + "<p>Phone numbers and codes are said twice, which is part of it.</p>", "Measured on the clips", "m-cost"),
    ])


def earlier(d: dict) -> str:
    """Numbers, last tab: the benchmark of 24 December, in one card."""
    runs = d["runs"]
    v3, e3, v4, e4 = (runs[m] for m in ("bulbul:v3", "eleven_v3", "bulbul:v4-flash", "eleven_v4"))
    if [r["b"]["verdict"] for r in (v3, e3, v4, e4)] != ["gain", "gain", "no difference", "no difference"]:
        raise SystemExit("the verdicts of the earlier benchmark changed: rewrite its card")
    if any(r["a"]["verdict"] != "no difference" for r in runs.values()):
        raise SystemExit("read-back now differs from redrawing on a model: rewrite the card of the earlier benchmark")
    cite("HANDOFF.md", "Without Whisper the result is +35 -26, p 0.31, no difference")
    rows = [(f'<code>{m}</code><br><small>{r["vendor"]}, {r["age"]}</small>', *(100 * r["heard"][arm] / r["n"] for arm in ("level0", "adaptive"))) for m, r in runs.items()]
    alt = "Values heard on four models: " + "; ".join(f"{m}, {a:.1f}% as written and {b:.1f}% in the other version" for m, (_, a, b) in zip(runs, rows, strict=True))
    return grid([card("An earlier wording helped two older models, not two current ones", dumbbells(rows, 40, 100, "Earlier wording, with read-back", alt, "Values heard, %, on a simulated phone line. Higher is better.")
                      + f"""<p>This benchmark, of 24 December 2026, tested an earlier wording and not natural speech. It added a read-back: a recogniser transcribed each clip, and a value it missed was tried again.</p>
<p>The gain on <code>bulbul:v3</code> is weak, and it is gone without one of the recognisers, Whisper. Read-back gave no gain of its own on any model.</p>
<p class="src">{v4['n']} values a model, {e3['n']} on <code>eleven_v3</code>. Other lines and another wording, so these figures cannot be set beside those of 29 December.</p>""",
                      MEASURED, "m-earlier", "wide-card")])


def measured(d: dict) -> str:
    parts = (("score", "Heard or not", not_heard(d)), ("format", "By format", by_format(d)), ("form", "How it is said", how_said(d)), ("earlier", "Earlier benchmark", earlier(d)))
    return view("measured", "Numbers", f"Natural speech got more values across on Sarvam’s current model, and made no difference in a smaller run on ElevenLabs. Every count of values is from recognisers. {LISTENING}",
                tabs("part", [(k, v) for k, v, _ in parts], "Kind of result") + "".join(f'<div data-part="{k}">{body}</div>' for k, _, body in parts))


def friction(d: dict) -> str:
    v4, v3, e4, e3 = (d["runs"][m]["faults"] for m in ("bulbul:v4-flash", "bulbul:v3", "eleven_v4", "eleven_v3"))
    of = lambda f, k: f"{f[k][1][0]} of {f[k][0]}" if f[k][0] >= ENOUGH else how_often(f[k])  # noqa: E731
    words = [how_often(f[k]) for f, k in ((v4, "1"), (v3, "1"), (e4, "1"), (v4, "10"), (v3, "10"), (e4, "10"), (e4, "2"), (v3, "2"), (v4, "2"), (e3, "6"))]
    if words != ["all", "all", "none", "all", "all", "most", "most", "most", "about half", "all"]:
        raise SystemExit(f"the fault counts changed: rewrite the friction cards. {words}")
    cite(FINDINGS, "eleven_v4 reads Indian English dates month first, 6 of 6", "it read dates day first, 9 of 9",
         '`apply_text_normalization: "on"` gave the same reading on 10 of 10 misread items', "was refused: HTTP 400",
         "12 of 12 times (6 per model) were read as hour and minute only", "English kept it",
         "12 of 12, 6 per model", "All 48 `bulbul:v3` value readings and 16 of the 48 `bulbul:v4-flash` ones",
         "plus 19 pilot lines", "The switch fixed nothing we measured", "| line break | **0** / 670 / 650 / **0** | 552 / 545 / 525 / 542 | 190 / 245 / 0 / 15 | 277 / 20 / 190 / 0 |",
         "none (0 of 244)", "character times (113 of 113)", "character times (80 of 80)", "48 / 3 / 0 of 51", "383 / 808 / 1090",
         "| phone | 8 / 0 / 0 | 8 / 0 / 0 | 3 / 1 / 0 | 8 / 0 / 0 |", "| otp | 8 / 0 / 0 | 8 / 0 / 0 | 1 / 1 / 2 | 8 / 0 / 0 |")
    cite("docs/friction.md", "ignored: 0.7→0.99, 1.2→1.00 (n=8 each)", "ignored: 0.7→0.98, 1.2→1.00 (n=8 each; weaker result)", "obeyed: 0.7→0.75, 1.3→1.34 (n=16 each)",
         "obeyed: 0.7→0.69, 1.3→1.33 (n=16 each)", "समय छः बजकर तीस मिनट है", "के बी फोर सेवन डी नाइन", "शाम 5:55 बजे",
         "दोन हजार त्रिसो चौवन्नालीस रूपी सात पैसे", "IndicConformer alone | 15 of 19 | 0 of 19 | 17 of 19", "come mostly from this project's own text and settings, not from the")
    old = d["runs"]["eleven_v3"]
    lost = d["evals"]["sarvam"]["faults"]["faults"]["AM, PM or part of day lost"]["level0"]
    paise = d["evals"]["eleven"]["friction"]["forms"]['"point" in rupees']["level0"]
    if how_often((paise["n"], (paise["fault"],), None)) != "some" or not d["evals"]["eleven"]["faults"]["faults"]["day and month swapped"]["level0"]["primary"]:
        raise SystemExit("the ElevenLabs faults in the evaluation changed: rewrite the friction cards")

    def item(name, title, models, top, says, found, why, control):
        rows = (("How it was found", found), ("Why it matters on a call", why), ("What might remove it", control))
        return card(title, top + f"<p>{says}</p>" + more("How found, why it matters, what would help",
                    '<dl class="stack">' + "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in rows) + "</dl>"), models, name)

    sarvam = "Sarvam <code>bulbul:v4-flash</code> and <code>bulbul:v3</code>"
    items = [
        item("f-dates", "English slash dates are read month first", "ElevenLabs <code>eleven_v4</code>", example("09/01/2027", "said “September first”"),
             "In India it is 9 January. It happened to every slash date in the benchmark’s English call lines, and to none in the other languages.",
             "In one-value sentences first, where every English slash date was read month first. It was predicted before the benchmark, which showed it again. So did the evaluation of 29 December.",
             "The wrong reading is another real date, so nothing tells the caller that it is wrong.",
             "A date-order setting. <code>language_code: \"en-IN\"</code> was refused with HTTP 400, and <code>apply_text_normalization</code> left the reading as it was."),
        item("f-ampm", "AM and PM are dropped", sarvam, example('<span lang="hi-IN">6:30 PM</span>', 'said <span lang="hi-IN">छः बजकर तीस मिनट</span>, “six thirty”'),
             "In every short Hindi, Marathi and Gujarati test sentence, on both models. English kept it.",
             f"In one-value sentences, transcribed word for word and graded by hand. The evaluation of 29 December showed it on call lines too: on <code>bulbul:v4-flash</code> the half of the day was lost in {lost['primary']} of {lost['n']} times, written with AM or PM or on the 24-hour clock.",
             "The caller cannot tell a morning visit from an evening one.",
             "Reading times by their own rule: say the part of the day in the sentence’s language."),
        item("f-money", "Money is read like a plain decimal", "Sarvam, both models; in part ElevenLabs <code>eleven_v4</code>", example("₹4,729.85", "said “… point eight five rupees”"),
             "Both Sarvam models did this with every amount with paise in the benchmark’s call lines. <code>eleven_v4</code> did not do it there, but did it with some amounts in the later evaluation.",
             f"Seen in the benchmark transcripts. “Point” before lakh or crore came in every such amount on the Sarvam models and in most on <code>eleven_v4</code>. The English word “rupees” was said in the other three languages in "
             f"{of(v4, '11')} amounts on <code>bulbul:v4-flash</code>, {of(v3, '11')} on <code>bulbul:v3</code> and {of(e4, '11')} on <code>eleven_v4</code>.",
             "The value can be worked out, so the score does not show the fault. It is not how a person reads out a bill.",
             "Reading money by its own rule: two decimals after ₹ are paise."),
        item("f-clock", "The clock word is said twice", "Sarvam and ElevenLabs, current and older", example('<span lang="hi-IN">शाम 5:55 बजे</span>', "said close to “five o’clock fifty-five minutes o’clock”, on <code>eleven_v4</code>"),
             "In the benchmark, in most times not on the hour on <code>eleven_v4</code> and <code>bulbul:v3</code>, and in about half on <code>bulbul:v4-flash</code>.",
             "Seen in the benchmark transcripts, and counted again in <a href=\"#m-form\">the evaluation</a>. It was seen on <code>eleven_v3</code> too, which had very few such times.",
             "The time is still clear, but the caller has to hear past an extra word.",
             "Taking in the clock word that is already in the text."),
        item("f-codes", "Codes switch to English digits", sarvam, example("KB47D9", 'said <span lang="hi-IN">के बी फोर सेवन डी नाइन</span>, with the digits in English'),
             "In every short Hindi, Marathi and Gujarati test sentence, on both models.",
             "In short sentences. On call lines one recogniser alone shows it in most codes; the other two write figures, so they cannot confirm it.",
             "A code is written down character by character, so the caller has to follow every switch of language.",
             "Reading codes by their own rule, in the sentence’s language."),
        item("f-switch", "The normalisation switches changed nothing we measured", "Sarvam and ElevenLabs", "",
             "Normalisation turns digits into words before they are said. Each API has one switch for all of it: <code>enable_preprocessing</code> and <code>apply_text_normalization</code>. Neither fixed any of the misread values we sent again.",
             "The same texts were sent again with only that field changed. Sarvam: 48 readings and 19 call lines on <code>bulbul:v3</code>, 16 readings on <code>bulbul:v4-flash</code>. ElevenLabs: 10 misread items on <code>eleven_v4</code>. Small probes, all of them.",
             "One switch cannot say “money this way, codes that way”, and the call gives no sign that it had no effect.",
             "A setting for each kind of value, and documents that say what it changes on each model."),
        item("f-speed", "<code>speed</code> is accepted and had no effect we measured", "ElevenLabs <code>eleven_v4</code> and <code>eleven_v3</code>", example("<code>speed: 0.7</code>", "came back at the normal speed"),
             "The request returns HTTP 200, and nothing says that the setting was not used.",
             "Measured on the audio, a small probe of 8 clips a setting: speaking time without pauses, against the default. On <code>eleven_v4</code>, 0.7 gave 0.99 and 1.2 gave 1.00. On <code>eleven_v3</code>, 0.98 and 1.00, a weaker result. The <code>eleven_v4</code> model page says it has no speed slider; the API does not say so when you send one.",
             "Someone writing down a one-time code may need it slower.",
             "Support for it, or an error when a model does not use a setting."),
        item("f-pause", "No setting we tested slows one value or sets a pause", "All four models", "",
             "Speed, where it works, acts on the whole request. Punctuation gives a pause, but not of a chosen length: on <code>bulbul:v3</code> the same line break gave over half a second in Marathi and Gujarati, and nothing in Hindi and English.",
             "Silence measured on the audio at one fixed place in a sentence, one to three sentences for each case, so a small probe. <code>bulbul:v4-flash</code> paused for about half a second in every language, <code>eleven_v4</code> unevenly. "
             "ElevenLabs also documents audio tags, which were not tested.",
             "A short silence before a number is a cue to pick up a pen.",
             "A pause tag with a length, and a speed for a part of the text."),
        item("f-timings", "Sarvam gives no word timings", sarvam, fig("0 of 488", "answers with timings, counted from the responses; ElevenLabs 193 of 193", 193),
             "The answer is audio alone. ElevenLabs returns a time for every character.",
             "Every answer of the first test round was checked for them.",
             "Without them an application cannot find the number in the audio, to slow it or put a pause before it, unless it runs a second model.",
             "Start and end times for each word in the response."),
        item("f-older", "The older ElevenLabs model gets the number itself wrong", "ElevenLabs <code>eleven_v3</code>", fig(f"{old['heard']['level0']} of {old['n']}", f"values heard as written; {old['heard']['level1']} with values written as words. {MEASURED}", old["n"]),
             "<code>₹2,344.75</code> in Marathi came out garbled, with seven paise for seventy-five.",
             "By recognisers on call lines. The transcript: <span lang=\"mr-IN\">दोन हजार त्रिसो चौवन्नालीस रूपी सात पैसे</span>. The month went unnamed in every slash date.",
             "The caller hears a different amount.",
             "Moving to <code>eleven_v4</code>, or sending values written as words."),
    ]
    asks = [
        card("A date order", "<p>Day first, month first or year first, set in the request.</p><p class=\"was\">Until then: write the month as a word.</p>", "Aimed at slash dates"),
        card("Normalisation for each kind of value", "<p>Money, date, time, phone and code, each with its own rule.</p><p class=\"was\">Until then: write every value as words.</p>", "Aimed at paise, lakh and crore, AM and PM, clock words, code digits"),
        card("A value said twice, or slowly", "<p>A mark on one value, for a caller who is writing it down.</p><p class=\"was\">Until then: put the value in the text twice.</p>", "Aimed at codes and phone numbers too fast to note"),
        card("A pause of a chosen length", "<p>In milliseconds, before a value and between its groups.</p><p class=\"was\">Until then: punctuation, with no promise about its length.</p>", "Aimed at the missing cue before a value"),
        card("Word timings", "<p>Start and end of each word in the response.</p><p class=\"was\">Until then: a second model that aligns text and audio.</p>", "Aimed at finding the value in the audio"),
        card("None of these is proven to help a caller", "<p>The tests show the faults. They do not show that a new setting would make a value easier to catch.</p>", "What we do not know"),
    ]
    works = [
        card("<code>eleven_v4</code> reads Hindi, Marathi and Gujarati well", fig("48 of 51", "values read correctly in short sentences, by one recogniser’s transcripts", 51) + "<p>As written, with no help. Paise and codes were right.</p>", "ElevenLabs"),
        card("Phone numbers and six-digit passwords come digit by digit", "<p>In every short test sentence, on both models, and in the language of the sentence. A small probe.</p>", "Sarvam"),
        card("<code>pace</code> does what it says", "<p>Asked for slower or faster speech, both models gave very nearly what was asked. A small probe, measured on the audio.</p>", "Sarvam"),
        card("<code>bulbul:v4-flash</code> is quick", fig("383 ms", "median for a short sentence, 244 requests", 244) + "<p>Timed from one machine.</p>", "Sarvam"),
        card("Character times come with every answer", fig("193 of 193", "answers, counted from the responses", 193) + "<p>Down to each digit, which makes repairs possible.</p>", "ElevenLabs"),
        card("Verbatim transcripts keep numbers as they were said", "<p>Most findings here rest on <code>saaras:v4</code> in verbatim mode.</p>", "Sarvam speech-to-text"),
    ]
    note = """<p>“Short sentences” hold one value each: one take, transcribed by one recogniser, graded by hand. “Call lines” are whole sentences, counted when two of three recognisers agree.
The API tests and the benchmark ran on 24 December 2026, the evaluation on 29 December.</p>"""
    parts = (("wrong", "What goes wrong", items), ("asks", "What to ask for", asks), ("works", "What works well", works))
    return view("friction", "Friction in the APIs", f"What the speech APIs make hard, and on which model. Most of it comes from small probes, not measurements: they show that a fault happens, not how often. {LISTENING}",
                tabs("part", [(k, v) for k, v, _ in parts], "Kind of finding")
                + "".join(f'<div data-part="{k}">{grid(cards)}</div>' for k, _, cards in parts) + more("How these were tested", note))


RULES = (
    ("Paise are a number, never “point”", "Amount", ("amount with paise",),
     "An amount with paise is said in full, with the paise as one number. In English the currency sign and the commas decide between lakh and million."),
    ("Halves and quarters are words, at every size", "Amount and quantity", ("thousand", "amount in decimal lakh or crore", "lakh crore", "quantity with a half or quarter"),
     "Only when the value is exactly a quarter, a half or three quarters, with nothing left over: ₹1,550, ₹1,500.50 and ₹1.2 crore are said in full. English keeps small ones plain: ₹150 is “one hundred and fifty rupees”, "
     "₹1,250 is “one thousand two hundred and fifty rupees”, and a bare 0.5 is “zero point five”."),
    ("A hyphen between two values is “to”", "Range of times, dates or amounts", ("times", "dates"),
     "When the two values are of the same kind. The part of the day is said once if both times share it. The same hyphen is a pause in a phone number and “dash” in a code."),
    ("The month is always said by name", "Date", ("date with slashes",),
     "A four-digit first field is the year. A field above 12 is the day. Otherwise India reads day first, and an option changes that."),
    ("The part of the day is a word", "Time", ("time with AM or PM",),
     "In the sentence’s language: morning from 5, afternoon from 12, evening from 5, night from 8. Hours and minutes are said as numbers. A bare 6:45 gets no part of the day, because the text does not say which."),
    ("A phone number is said digit by digit, twice", "Phone number", ("phone number",),
     "In the groups as written, where a space or a hyphen is a pause, and never “double”. The second time comes after the sentence, behind “I repeat” or its counterpart."),
    ("A code is spelt, its hyphen is “dash”, and it is said twice", "Code", ("code with a hyphen",),
     "One character at a time. Letters are never read as a word."),
    ("Any other decimal is “point”", "Quantity", ("quantity with another decimal",),
     "Then the digits one at a time. Money never uses it when it has one or two decimals."),
)
# Examples in text only, with no clip: (kind, language, sentence, the value in it). Today's code says them.
MORE_EXAMPLES = (
    ("thousand", "hi-IN", "आपका बिल ₹1,500 है।", "₹1,500"), ("thousand", "mr-IN", "तुमचे बिल ₹1,500 आहे.", "₹1,500"),
    ("thousand", "gu-IN", "તમારું બિલ ₹1,500 છે.", "₹1,500"), ("thousand", "en-IN", "Your bill is ₹1,500 today.", "₹1,500"),
    ("lakh crore", "hi-IN", "कुल बजट ₹1.5 लाख करोड़ है।", "₹1.5 लाख करोड़"), ("lakh crore", "mr-IN", "एकूण बजेट ₹1.5 लाख कोटी आहे.", "₹1.5 लाख कोटी"),
    ("lakh crore", "gu-IN", "કુલ બજેટ ₹1.5 લાખ કરોડ છે.", "₹1.5 લાખ કરોડ"), ("lakh crore", "en-IN", "The budget is ₹1.5 lakh crore this year.", "₹1.5 lakh crore"),
    ("times", "hi-IN", "डॉक्टर 10:30-11:30 AM मिलेंगे।", "10:30-11:30 AM"), ("times", "mr-IN", "डॉक्टर 10:30-11:30 AM भेटतील.", "10:30-11:30 AM"),
    ("times", "gu-IN", "ડૉક્ટર 10:30-11:30 AM મળશે.", "10:30-11:30 AM"), ("times", "en-IN", "The doctor is in 10:30-11:30 AM today.", "10:30-11:30 AM"),
    ("dates", "hi-IN", "दफ़्तर 27 दिसंबर-2 जनवरी बंद है।", "27 दिसंबर-2 जनवरी"), ("dates", "mr-IN", "कार्यालय 27 डिसेंबर-2 जानेवारी बंद आहे.", "27 डिसेंबर-2 जानेवारी"),
    ("dates", "gu-IN", "ઓફિસ 27 ડિસેમ્બર-2 જાન્યુઆરી બંધ છે.", "27 ડિસેમ્બર-2 જાન્યુઆરી"), ("dates", "en-IN", "The office is closed 27 December-2 January this year.", "27 December-2 January"),
)


def style(d: dict) -> str:
    cite("docs/natural-speech.md", "05:00 to 11:59 morning, 12:00 to 16:59 afternoon, 17:00 to 19:59 evening, 20:00 to 04:59 night",
         "a four-digit first field is year first", "Never \"double\"", "The month is always said by name")
    cards = []
    changed = sorted(k for k, sent in d["heard"].items() if d["pairs"][k]["said"] != sent)
    if changed != ["en-w2", "en-w7", "hi-w2", "mr-w2"]:
        raise SystemExit(f"other wordings changed since the listener heard them: {changed}. Rewrite this section")
    lines = [x for x in all_lines() if x["id"] in d["heard"]]
    lines += [dict(id="", case=case, language=lang, text=text, shown=shown) for case, lang, text, shown in MORE_EXAMPLES]
    for title, kind, cases, rule in RULES:
        rows = ""
        for x in sorted(lines, key=lambda x: cases.index(x["case"]) if x["case"] in cases else 99):
            if x["case"] in cases:
                lang, said = x["language"], say(x["text"], x["language"])
                part = spoken(x["text"], x["shown"], said)
                again = " <small>(twice)</small>" if said.count(part) > 1 else ""
                if x["id"] == "gu-w2":
                    again = " <small>(not a half or a quarter, so in full)</small>"
                rows += (f'<div data-lang="{lang[:2]}"><p class="from" lang="{lang}">{escape(written(x["text"], x["shown"]))}</p>'
                         f'<p class="to" lang="{lang}">{escape(part)}{again}</p></div>')
        cards.append(card(title, f'<div class="egs">{rows}</div>' + rule_result(d["evals"]["sarvam"], title) + more("The rule", f"<p>{rule}</p>"), kind))
    kinds = d["evals"]["sarvam"]["splits"]["kind"]
    for k in ("time", "date", "phone"):
        must(kinds[k], BETTER, k)
    must(kinds["amount"], SAME, "amounts"), must(kinds["quantity"], SAME, "quantities")
    about = f"""<p>{LISTENING} Some wordings were changed or added afterwards, the half and quarter words in amounts and the ranges among them. The commas are short pauses.</p>
<p>The <a href="#measured">evaluation of 29 December</a> tested the whole set of rules at once, not one rule against another.</p>"""
    return view("style", "Natural speech", "This project’s own wording rules, meant to sound the way people say these values. On Sarvam’s current model they got more times, dates and phone numbers across, and made no difference to amounts and quantities. Other speakers may prefer other words.",
                language_tabs() + grid(cards, "four") + more("How the rules were checked", about))


def decisions(d: dict) -> str:
    runs = d["runs"]
    cite("DECISIONS.md", "gave 53/99 where each recogniser alone gave 66/99", "scored by two recognisers that are not the loop's", "Audiobook narration; jingles",
         "The lenient matcher scores the vendors' own default faults (dropped AM/PM, bare-digit dates) as correct")
    cite("docs/judges.md", "| Whisper, 34 clips (`docs/kaggle.md`) | 27.8% | 82.4% | 55.9% |", "| IndicConformer, the same 34 | 21.5% | 24.7% | 22.7% |")
    cite(CARD, "Four one-way discordant utterances passed the old rule at p = 0.125")
    cite(PLAN, "A version is better if the 95 % interval of the difference leaves out zero", "The interval resamples whole sentences, not lines")
    if runs["bulbul:v3"]["a"]["verdict"] != "no difference":
        raise SystemExit("read-back now beats redrawing: rewrite the decision about the control")
    cite("HANDOFF.md", "The three cards hold 10 hypotheses for the four models. 4 were not supported")
    cite("DECISIONS.md", "All amounts take half and quarter words under the same rule as quantities, at every size", "Amounts with paise or a remainder stay standard.",
         'between two values of the same kind it is a range and is said as "to"; inside a phone number it is a pause; inside a code it is "dash"')
    cite("docs/natural-speech.md", '"Quarter to seven" makes the listener subtract to write 6:45')
    a = runs["bulbul:v3"]["a"]
    test = [
        ("The use case is values on calls", "audiobook narration, or jingles",
         "A value is heard or it is not, so the result can be scored. Narration would need many listeners to judge taste.", ""),
        ("“Heard” means two of three recognisers", "one recogniser, or full agreement", "No single recogniser is good enough in every language, and full agreement is too harsh.",
         "On 34 public clips chosen for digits, Whisper’s word error rate was 27.8% in Hindi, 82.4% in Marathi and 55.9% in Gujarati; IndicConformer’s was 21.5%, 24.7% and 22.7%. On noisy English pilot clips, two recognisers that both had to agree found 53 of 99 values, where each alone found 66."),
        ("The recogniser that checks a clip never scores it", "using it as one of the three",
         "In the earlier benchmark a recogniser read each clip back, and a missed value was tried again until that recogniser was satisfied. If it also scored, it would be marking its own work.", ""),
        ("Matching is strict", "accepting “six thirty” for 6:30 PM", "A time needs its half of the day and a date needs its month. A looser matcher passed two of the faults under test.",
         "Those two were a dropped PM, and a date read as bare digits. The rule was added in the earlier benchmark, after its plan was closed and before any of its test clips was scored. The evaluation used it from the start."),
        ("The rule is written down before each run", "deciding what counts after seeing the numbers", "A card names the question, the measure, the winning rule and the spending limit. Wrong guesses stay visible.",
         "In the earlier benchmark several predictions were not supported, among them a gain on <code>bulbul:v4-flash</code> with the wording of that time."),
        ("The control is the same words, drawn again", "comparing the read-back with a single take", "This was in the earlier benchmark. Speech models give different audio each time, so three tries can beat one by luck alone.",
         f"Against the same text drawn up to three times, read-back showed no gain. Only <code>bulbul:v3</code> gave it a real test ({a['up']} values against {a['down']} in {runs['bulbul:v3']['n']}, {p_is(float(a['p']))}). Without this control the read-back would have taken credit that belongs to the wording."),
        ("A gain needs an interval that leaves out zero", "comparing the two averages", "The interval resamples whole sentences, because lines made from one sentence tend to fail together. Anything that reaches zero is “no difference”.",
         "The earlier benchmark resampled lines and asked for a second, exact test as well, because four one-way differences had passed its interval alone at p 0.125."),
        ("New wording never changes the old one", "improving the wording in place", "The benchmark’s wording stays byte for byte the same, so its results can be replayed from the stored audio at no cost.",
         "The benchmark names the wording it was run with. Natural speech, which the evaluation tested, is a separate, named version."),
    ]
    say = [
        ("A clock time is said as numbers", "“quarter to seven” by default", "“Quarter to seven” makes the caller subtract to write 6:45. “Six forty five” does not. The quarter and half words are an option.", ""),
        ("A hyphen in a code is said, as “dash”", "a silent pause", "The application does not know which codes need the hyphen when they are typed back. The cost is an extra word in codes that do not.", ""),
        ("Phone numbers and codes are said twice", "saying them once, and letting the caller ask", "The caller gets a second chance to write the value down. Whether the second saying helps has not been tested apart. An option turns it off.", ""),
        ("A hyphen is read by what stands around it", "a separate fix for each case", "Between two values of the same kind it is “to”: 10:30-11:30 AM is “ten thirty to eleven thirty in the morning”. In a phone number it is a pause, in a code “dash”.", ""),
        ("Amounts take half and quarter words at every size", "standard notation below one lakh",
         "The aim is to say an amount as people say it aloud: ₹1,500 is <span lang=\"hi-IN\">डेढ़ हज़ार रुपये</span>, “one-and-a-half thousand rupees”. It is a choice of style: amounts showed no difference in the evaluation.",
         "It is the same rule as for quantities. It holds only when nothing is left over: ₹1.2 crore is “one crore twenty lakh”. An amount with paise is said in full."),
    ]
    show = lambda items: grid([card(t, f'<p class="was">Instead of {b}.</p><p>{c}</p>' + (more("The evidence", f"<p>{e}</p>") if e else "")) for t, b, c, e in items], "four")  # noqa: E731
    parts = (("test", "How it is tested", test), ("say", "How values are said", say))
    return view("decisions", "Decisions and why", "The choices a reader is most likely to question, each with the alternative and the reason.",
                tabs("part", [(k, v) for k, v, _ in parts], "Kind of decision") + "".join(f'<div data-part="{k}">{show(items)}</div>' for k, _, items in parts))


MOON = '<svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></svg>'
SUN = ('<svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/>'
       '<path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>')
BRAND = ('<svg viewBox="0 0 32 32" aria-hidden="true"><rect x="2" y="7" width="28" height="18" rx="5" class="b-tint"/>'
         '<path d="M7 14v4M12 10v12M17 13v6M22 9v14M27 14v4" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>')
NAV = (("overview", "Overview", opening), ("listen", "Before/After", listen), ("measured", "Numbers", measured), ("friction", "Friction", friction),
       ("style", "Natural speech", style), ("decisions", "Decisions", decisions))
FONTS = """<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;family=IBM+Plex+Sans:wght@400;500;600;700&amp;display=swap">"""


def page(d: dict) -> str:
    body = "\n".join(part(d) for _, _, part in NAV)
    links = "".join(f'<a href="#{k}">{v}</a>' for k, v, _ in NAV)
    about = "Critical values said clearly on phone calls, in Hindi, Marathi, Gujarati and Indian English. What four speech models do with amounts, dates, times, phone numbers and codes, before and after the values are written as words."
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>natspeak: critical values said clearly on phone calls</title>
<meta name="description" content="{about}">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
{FONTS}
<link rel="stylesheet" href="style.css">
<script src="page.js" defer></script>
</head>
<body>
<header class="top"><div class="wrap">
<a class="brand" href="#overview">{BRAND}<span>natspeak<small>Critical values said clearly on phone calls</small></span></a>
<nav aria-label="Sections"><div class="pages">{links}</div></nav>
<button class="theme" type="button" aria-label="Switch between light and dark" hidden>{MOON}{SUN}</button>
</div></header>
<main>
{body}
</main>
<footer class="site"><div class="wrap"><span>An independent test. Not affiliated with Sarvam or ElevenLabs.</span><span>Tests ran from 24 to 29 December 2026. The limits of these results are listed in the project README.</span></div></footer>
</body>
</html>
"""


def build(out: Path = OUT) -> Path:
    html = page(load())
    out.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").touch()
    (out / "index.html").write_text(html, "utf-8")
    return out / "index.html"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips", choices=("before", "after"), help="make or fetch this side's clips and read-backs, no page")
    p.add_argument("--texts", action="store_true", help="save the natural-speech text of every line, from the code as it is")
    p.add_argument("--only", help="with --clips: a regular expression on line ids")
    args = p.parse_args()
    if args.texts:
        write_texts()
    elif args.clips:
        make_clips(args.clips, args.only)
    else:
        print(build())


if __name__ == "__main__":
    main()
