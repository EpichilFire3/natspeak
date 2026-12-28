"""Build the listening page for the natural-speech wordings: lines to clips to site/wording/.

    uv run --no-sync python scripts/build_wording_check.py --texts                 what would be sent (free)
    uv run --no-sync python scripts/build_wording_check.py --only 'hi-w1|gu-w5'    these clips, no page
    uv run --no-sync python scripts/build_wording_check.py                         every clip and the page

The plan is out/natural-speech/CARD.md. The lines are in out/natural-speech/lines.json; `sent` there is
written by this script from normalize(text, language, style="v3"). One plain request a line: default voice,
vendor defaults, no delivery lever, no read-back, no phone line. Clips come through the kit's cache, so a
second run costs nothing and gives the same files (KIT_CACHE_MODE=replay, the default, never calls the
vendor). To make clips, set KIT_CACHE_MODE=record and the caps that --texts prints. Any refusal stops the run;
nothing is sent twice. The page (index.html, style.css, app.js) is a copy of site/check/, but its last screen
names score_wording.py, the scorer of this page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

from voice_ai.cache.store import CacheStore, cached_synth
from voice_ai.contracts import Provider, SynthRequest, SynthStatus
from voice_ai.cost.guard import CostGuard, estimate_inr
from voice_ai.providers.registry import get_provider
from voice_ai.text.normalize import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_check import PAGE, to_mp3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "out/natural-speech/lines.json"
SITE, OUT = ROOT / "site/check", ROOT / "site/wording"
CHECK_SCORER, SCORER = "scripts/score_check.py", "scripts/score_wording.py"
PROVIDER, MODEL = "sarvam", "bulbul:v4-flash"
LANGS = ("hi", "mr", "gu", "en")
SEED = 20261227
CEILING_INR = 10.0  # the card: every clip of the page, pilot included
CHARS_ALLOWANCE = 5000  # INR 10 at the list price
FIELDS = ("id", "language", "kind", "case", "text", "shown", "sent")


def load_lines(path: Path) -> list[dict]:
    """The lines with `sent` worked out afresh."""
    lines = json.loads(path.read_text(encoding="utf-8"))
    if len({x["id"] for x in lines}) < len(lines):
        raise SystemExit("two lines have the same id")
    out = []
    for x in lines:
        if x["shown"] not in x["text"]:
            raise SystemExit(f"{x['id']}: the value shown is not in the text")
        out.append({**x, "sent": normalize(x["text"], x["language"], style="v3").text})
    return [{k: x[k] for k in FIELDS} for x in out]


def cost(lines: list[dict]) -> float:
    return sum(estimate_inr(PROVIDER, MODEL, len(x["sent"])) for x in lines)


def synth(line: dict, provider: Provider, store: CacheStore) -> Path:
    """The vendor's own audio, from the cache where it is there."""
    req = SynthRequest(provider=PROVIDER, model=MODEL, text=line["sent"], language=line["language"])
    result = cached_synth(provider, req, store)
    if result.status is not SynthStatus.ok or result.audio_path is None:
        raise SystemExit(f"{line['id']}: {result.status.value} {result.error_code}: {result.error_detail}. "
                         "Stopped; what was paid for is cached.")
    return Path(result.audio_path)


def order(lines: list[dict], lang: str) -> list[dict]:
    """A seeded random order in which no kind follows itself."""
    rng = random.Random(f"{SEED}-{lang}")
    mine = sorted((x for x in lines if x["language"].startswith(lang)), key=lambda x: x["id"])
    for _ in range(1000):
        rng.shuffle(mine)
        if all(a["kind"] != b["kind"] for a, b in zip(mine, mine[1:], strict=False)):
            break
    return mine


def page_html() -> str:
    """The by-ear page with this page's own scorer in the command on its last screen."""
    html = (SITE / "index.html").read_text(encoding="utf-8")
    if html.count(CHECK_SCORER) != 1:
        raise SystemExit(f"{SITE}/index.html does not name {CHECK_SCORER} exactly once")
    return html.replace(CHECK_SCORER, SCORER)


def write_page(lines: list[dict], audio: dict[str, Path], out: Path) -> str:
    """The page folder, from the vendor's audio of every line. Returns the build."""
    import soundfile as sf

    shutil.rmtree(out / "clips", ignore_errors=True)
    (out / "clips").mkdir(parents=True)
    for name in PAGE:
        shutil.copyfile(SITE / name, out / name)
    (out / "index.html").write_text(page_html(), encoding="utf-8")
    stamp, sets, trials = hashlib.sha256(), {}, {}
    for lang in LANGS:
        shown, seconds = [], 0.0
        for x in order(lines, lang):
            # Named after the text sent, so that a fixed wording is not played from the browser's cache.
            digest = hashlib.sha256(f"{SEED}|{x['id']}|{x['sent']}".encode()).hexdigest()[:10]
            tid, clip = f"t{digest}", f"clips/{x['id']}-{digest}.mp3"
            to_mp3(audio[x["id"]], out / clip)
            seconds += sf.info(audio[x["id"]]).duration
            stamp.update(f"{tid} {x['shown']} ".encode() + (out / clip).read_bytes())
            shown.append({"id": tid, "clip": clip, "kind": x["kind"], "shown": x["shown"]})
            trials[tid] = {"lang": lang, "line": x["id"], "clip": clip} | {
                k: x[k] for k in ("kind", "case", "shown", "text", "sent")}
        sets[lang] = {"seconds": round(seconds), "trials": shown}
    build = stamp.hexdigest()[:8]
    # A script, because a page opened from disk may load scripts but not JSON.
    manifest = json.dumps({"build": build, "sets": sets}, ensure_ascii=False, indent=1)
    (out / "manifest.js").write_text(f"window.CHECK_MANIFEST = {manifest};\n", encoding="utf-8")
    key = {"build": build, "provider": PROVIDER, "model": MODEL, "style": "v3", "trials": trials}
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return build


def make(path: Path, out: Path, only: str | None = None, provider: Provider | None = None,
         store: CacheStore | None = None) -> str | None:
    """Clips, then the page (its build). With `only`, clips of the lines whose id it matches and no page."""
    lines = load_lines(path)
    if cost(lines) > CEILING_INR:
        raise SystemExit(f"all lines would cost INR {cost(lines):.2f}, over the card's {CEILING_INR:.0f}")
    memory = Path("/dev/shm")  # the WSL disk file grows with every write and never shrinks
    with tempfile.TemporaryDirectory(prefix="va-wording-", dir=memory if memory.is_dir() else None) as tmp:
        if provider is None:
            provider = get_provider(PROVIDER, out_dir=tmp)
            provider.http.max_attempts = 1  # a refusal stops the run, a 429 too
        store = store or CacheStore()
        path.write_text(json.dumps(lines, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        audio = {x["id"]: synth(x, provider, store) for x in lines if not only or re.fullmatch(only, x["id"])}
        if not audio:
            raise SystemExit("no line has that id")
        return None if only else write_page(lines, audio, out)


def show_texts(lines: list[dict]) -> None:
    for x in lines:
        print(f"{x['id']} {x['case']}\n  {x['text']}\n  {x['sent']}")
    spend, chars = CostGuard.from_settings().totals()
    used = chars.get(PROVIDER, 0)
    print(f"{len(lines)} lines, {sum(len(x['sent']) for x in lines)} characters, INR {cost(lines):.2f} at "
          f"list price. Ledger now: INR {spend:.2f}, {used} {PROVIDER} characters. Caps for this page:\n"
          f"export KIT_CACHE_MODE=record KIT_MAX_SPEND_INR={spend + CEILING_INR:.2f} "
          f"KIT_MAX_CHARS_SARVAM={used + CHARS_ALLOWANCE}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lines", type=Path, default=LINES)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--texts", action="store_true", help="print what would be sent and the cost, and stop")
    p.add_argument("--only", help="a regular expression on line ids: make these clips and no page")
    args = p.parse_args()
    if args.texts:
        return show_texts(load_lines(args.lines))
    build = make(args.lines, args.out, args.only)
    print(f"{args.out}: build {build}, {len(list((args.out / 'clips').glob('*.mp3')))} clips" if build
          else "clips made or found in the cache; no page written")


if __name__ == "__main__":
    main()
