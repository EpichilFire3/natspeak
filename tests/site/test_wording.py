"""The wording page: its builder on made-up lines with a stub for the vendor, and its scorer. No paid call."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from natspeak.audio import write_wav
from natspeak.cache.store import CacheMiss, CacheStore
from natspeak.contracts import SynthResult, SynthStatus

ROOT = Path(__file__).resolve().parents[2]
CHECK, SITE = ROOT / "site/check", ROOT / "site/wording"

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build, scorer = script("build_wording_check"), script("score_wording")

MADE_UP = [
    ("hi", "amount", "बिल ₹12.50 है।", "₹12.50"),
    ("hi", "amount", "बिल ₹13.50 है।", "₹13.50"),
    ("hi", "phone", "91111 22222 पर कॉल करें।", "91111 22222"),
    ("en", "code", "Your code is AB-12.", "AB-12"),
    ("en", "quantity", "It weighs 3.5 kilos.", "3.5 kilos"),
    ("en", "quantity", "It weighs 4.5 kilos.", "4.5 kilos"),
    ("en", "time", "Come at 6:45 PM.", "6:45 PM"),
]


class Stub:
    """Stands in for the vendor: a tone as long as the text, and a list of what it was sent."""

    name, models, adapter_version = "sarvam", [build.MODEL], "stub"

    def __init__(self, folder, code=None):
        self.folder, self.code, self.sent = folder, code, []

    def estimate_cost(self, req):
        return 0.0

    def synth(self, req):
        self.sent.append(req)
        if self.code:
            return SynthResult(request_hash="x", status=SynthStatus.rejected, error_code=self.code)
        path = self.folder / f"{len(self.sent)}.wav"
        write_wav(path, 0.1 * np.sin(np.arange(len(req.text) * 480) / 9).astype(np.float32), 24000)
        return SynthResult(request_hash="x", audio_path=path, sample_rate=24000)


@pytest.fixture(autouse=True)
def caps(monkeypatch):
    monkeypatch.setenv("KIT_MAX_SPEND_INR", "100")
    monkeypatch.setenv("KIT_MAX_CHARS_SARVAM", "30000")


def write_lines(path, lines=MADE_UP):
    rows = [{"id": f"{lang}-w{n}", "language": f"{lang}-IN", "kind": kind, "case": kind, "text": text,
             "shown": shown} for n, (lang, kind, text, shown) in enumerate(lines, 1)]
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


def manifest_of(folder):
    text = (folder / "manifest.js").read_text(encoding="utf-8")
    return json.loads(text.removeprefix("window.CHECK_MANIFEST = ").rstrip().removesuffix(";"))


# ---- the builder


@needs_ffmpeg
@pytest.mark.skipif(not (CHECK / "app.js").exists(), reason="needs the page files of site/check")
def test_lines_become_a_page_and_a_second_run_pays_nothing(tmp_path):
    lines, stub = write_lines(tmp_path / "lines.json"), Stub(tmp_path)
    store = CacheStore(tmp_path / "c", "record")
    name = build.make(lines, tmp_path / "page", provider=stub, store=store)
    assert len(stub.sent) == 7
    for req in stub.sent:  # one plain request a line: no voice, pace or other setting
        assert (req.provider, req.model) == ("sarvam", "bulbul:v4-flash")
        assert (req.voice, req.params) == ("default", {})
    kept = {x["id"]: x for x in json.loads(lines.read_text(encoding="utf-8"))}
    assert sorted(x["sent"] for x in kept.values()) == sorted(r.text for r in stub.sent)
    assert kept["en-w7"]["sent"] == "Come at six forty five in the evening."
    assert "I repeat" in kept["en-w4"]["sent"]  # the default options

    manifest = manifest_of(tmp_path / "page")
    key = json.loads((tmp_path / "page/key.json").read_text(encoding="utf-8"))
    assert manifest["build"] == key["build"] == name
    assert {lang: len(one["trials"]) for lang, one in manifest["sets"].items()} == {
        "hi": 3, "mr": 0, "gu": 0, "en": 4}
    played = [t for one in manifest["sets"].values() for t in one["trials"]]
    assert [t["id"] for t in played] == list(key["trials"])  # the scorer counts places from the key
    for t in played:
        assert set(t) == {"id", "clip", "kind", "shown"}
        k = key["trials"][t["id"]]
        assert (k["shown"], k["kind"], k["clip"]) == (t["shown"], t["kind"], t["clip"])
        assert k["sent"] == kept[k["line"]]["sent"] and k["text"] == kept[k["line"]]["text"]
        assert (tmp_path / "page" / t["clip"]).stat().st_size > 500
    for one in manifest["sets"].values():
        kinds = [t["kind"] for t in one["trials"]]
        assert all(a != b for a, b in zip(kinds, kinds[1:], strict=False))

    build.make(lines, tmp_path / "again", provider=stub, store=CacheStore(tmp_path / "c", "replay"))
    assert len(stub.sent) == 7
    files = sorted(f.relative_to(tmp_path / "page") for f in (tmp_path / "page").rglob("*") if f.is_file())
    assert len(files) == 7 + 5
    for f in files:
        assert (tmp_path / "page" / f).read_bytes() == (tmp_path / "again" / f).read_bytes(), f


def test_a_pilot_makes_only_its_lines_and_no_page(tmp_path):
    lines, stub = write_lines(tmp_path / "lines.json"), Stub(tmp_path)
    store = CacheStore(tmp_path / "c", "record")
    assert build.make(lines, tmp_path / "page", "hi-w1|en-w4", provider=stub, store=store) is None
    assert len(stub.sent) == 2 and not (tmp_path / "page").exists()


@pytest.mark.parametrize("code", [401, 402, 403, 429])
def test_a_refusal_stops_the_run(tmp_path, code):
    lines, stub = write_lines(tmp_path / "lines.json"), Stub(tmp_path, code)
    with pytest.raises(SystemExit, match=str(code)):
        build.make(lines, tmp_path / "page", provider=stub, store=CacheStore(tmp_path / "c", "record"))
    assert len(stub.sent) == 1 and not (tmp_path / "page").exists()


def test_nothing_is_sent_in_replay_or_over_the_ceiling(tmp_path):
    stub = Stub(tmp_path)
    with pytest.raises(CacheMiss):
        build.make(write_lines(tmp_path / "a.json"), tmp_path / "page", provider=stub,
                   store=CacheStore(tmp_path / "c", "replay"))
    long = [("en", "time", "Come at 6:45 PM. " + "Bring your papers. " * 300, "6:45 PM")]
    with pytest.raises(SystemExit, match="over the card's 10"):
        build.make(write_lines(tmp_path / "b.json", long), tmp_path / "page", provider=stub,
                   store=CacheStore(tmp_path / "c", "record"))
    assert not stub.sent


# ---- the page as built


@pytest.mark.skipif(not ((SITE / "key.json").exists() and (CHECK / "app.js").exists()),
                    reason="site/wording or site/check is not built")
def test_the_built_page_is_the_by_ear_page_with_its_own_clips():
    for name in ("style.css", "app.js"):
        assert (SITE / name).read_bytes() == (CHECK / name).read_bytes(), name
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert html == build.page_html()  # the by-ear page but for the scorer it names
    assert "python scripts/score_wording.py " in html and "score_check" not in html
    manifest, key = manifest_of(SITE), json.loads((SITE / "key.json").read_text(encoding="utf-8"))
    assert manifest["build"] == key["build"]
    count = {lang: len(one["trials"]) for lang, one in manifest["sets"].items()}
    assert count == dict.fromkeys(build.LANGS, 8)
    clips = {t["clip"] for t in key["trials"].values()}
    assert clips == {f"clips/{f.name}" for f in (SITE / "clips").iterdir()} and len(clips) == 32


# ---- the scorer

KEY = {"build": "abc", "trials": {
    f"t{n}": {"lang": lang, "line": f"{lang}-w{n}", "kind": kind, "shown": shown, "text": text,
              "sent": f"sent {n}"} for n, (lang, kind, text, shown) in enumerate(MADE_UP, 1)}}


def answer(trial, what, marks=(), note=""):
    return {"trial": trial, "answer": what, "replays": 0, "marks": list(marks), "note": note,
            "answered_at": f"2026-12-27T18:00:0{trial[1:]}"}


def results(path, answers, build="abc"):
    path.write_text(json.dumps({"format": "by-ear-check/2", "build": build, "session": path.stem,
                                "planned": len(answers), "answers": answers}))
    return path


def row(text, name):
    return next(line for line in text.splitlines() if line.split()[:1] == [name]).split()[1:]


def test_the_scorer_counts_and_lists_and_leaves_another_build_out(tmp_path):
    hindi = results(tmp_path / "hi.json", [answer("t1", "yes"),
                                           answer("t2", "no", ["wording"], "not said so"),
                                           answer("t3", "unsure", ["fast", "pauses"])])
    english = results(tmp_path / "en.json", [answer("t4", "yes", ["wrong"]), answer("t5", "yes")])
    old = results(tmp_path / "old.json", [answer("t6", "no")], build="xyz")
    rows, notes = scorer.load([hindi, english, old], KEY)
    text = scorer.report(rows, notes, KEY)
    assert "5 of 7 clips answered" in text and "old.json: made on build xyz" in text
    # clips, yes, no, not sure, too fast, pauses, wording, different value, with a note
    assert row(text, "amount") == "2 1 1 0 0 0 1 0 1".split()
    assert row(text, "phone") == "1 0 0 1 1 1 0 0 0".split()
    assert row(text, "all") == "5 3 1 1 1 1 1 1 1".split()
    assert row(text, "Hindi") == "3 1 1 1 1 1 1 0 1".split()
    assert row(text, "English") == "2 2 0 0 0 0 0 1 0".split()
    listed = text[text.index("Every clip"):]
    at = [listed.index(f"| {t['line']} |") for t in KEY["trials"].values()]
    assert at == sorted(at)
    assert ("Hindi 2 | hi-w2 | amount | ₹13.50\n  written: बिल ₹13.50 है।\n  sent:    sent 2\n"
            "  answer:  no | wording | note: not said so") in listed
    assert listed.count("answer:  none") == 2


def test_the_scorer_says_so_when_no_file_is_of_this_page(tmp_path, monkeypatch):
    old = results(tmp_path / "old.json", [answer("t1", "no")], build="xyz")
    (tmp_path / "key.json").write_text(json.dumps(KEY), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["score_wording.py", str(old), "--key", str(tmp_path / "key.json")])
    with pytest.raises(SystemExit, match="made on build xyz"):
        scorer.main()
