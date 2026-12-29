"""The by-ear check: what it asks, that the page gives nothing away, and the scorer's arithmetic."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site/check"
VOICE = ("sarvam", "bulbul:v3", "default")
ARMS = ("level0", "level1", "redraw", "adaptive")

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build, scorer = script("build_check"), script("score_check")

# (language, how many values) by verdict of (level0, redraw, adaptive)
PLAN = {
    (0, 1, 1): 3,  # B only
    (1, 0, 0): 2,  # B only, the other way
    (1, 0, 1): 2,  # A only
    (0, 0, 1): 1,  # A and B
    (1, 1, 1): 9,
    (0, 0, 0): 4,
}


def make_run(folder, channel_noise=True, **meta):
    """One value per line, the plan above in Hindi and English, with a short tone for every clip."""
    (folder / "judge/audio").mkdir(parents=True)
    rows, clips, copies, n = [], [], [], 0
    for lang in ("hi", "en"):
        for verdicts, count in PLAN.items():
            for _ in range(count):
                n += 1
                uid, value = f"{lang}-b{n:02d}", str(1000 + n)
                text = f"Pay ₹{value} now."
                utterance = {
                    "id": uid,
                    "language": f"{lang}-IN",
                    "text": text,
                    "spans": [{"kind": "amount", "char_start": 4, "char_end": 9, "value": value}],
                }
                heard = dict(zip(("level0", "redraw", "adaptive"), verdicts, strict=True)) | {"level1": 1}
                for arm in ARMS:
                    for channel in ("phone", "phone_noisy") if channel_noise else ("phone",):
                        cid = "|".join((uid, *VOICE, arm, channel))
                        path = f"audio/{len(copies)}.wav"
                        if channel == "phone":
                            tone = 0.1 * np.sin(np.arange(1600) * (0.1 + 0.002 * len(copies)))
                            sf.write(folder / "judge" / path, tone, 8000)
                        copies.append({"id": cid, "path": path, "language": f"{lang}-IN"})
                        clips.append(
                            {"id": cid, "channel": channel, "condition": arm, "utterance": utterance}
                        )
                        rows.append(
                            {
                                "utterance_id": uid,
                                "language": f"{lang}-IN",
                                "provider": VOICE[0],
                                "model": VOICE[1],
                                "voice": VOICE[2],
                                "channel": channel,
                                "condition": arm,
                                "span_index": 0,
                                # the noisy channel says the opposite: using it would show
                                "correct": bool(heard[arm]) == (channel == "phone"),
                                "recogniser": "panel",
                                "transcript": "kaggle-judge:whisper: SECRET-TRANSCRIPT",
                            }
                        )
    for name, lines in (("rows", rows), ("clips", clips), ("judge/manifest", copies)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (folder / "run.json").write_text(json.dumps({"strict_match": True} | meta))
    return folder


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return make_run(tmp_path_factory.mktemp("runs") / "made-up-run")


@pytest.fixture(scope="module")
def sets(run):
    return build.make_sets([run])


@pytest.fixture(scope="module")
def built(run, tmp_path_factory):
    if not (SITE / "app.js").exists():
        pytest.skip("needs the page files of site/check")
    out = tmp_path_factory.mktemp("page") / "check"
    build.build([run], out)
    return out


def manifest_of(folder):
    text = (folder / "manifest.js").read_text(encoding="utf-8")
    return json.loads(text.removeprefix("window.CHECK_MANIFEST = ").rstrip().removesuffix(";"))


# ---- what is asked


def test_every_disagreement_is_asked_in_both_arms_and_a_sample_of_the_rest(sets):
    assert set(sets) == {"hi", "mr", "gu", "en"} and not sets["mr"] and not sets["gu"]
    for lang in ("hi", "en"):
        ts = sets[lang]

        def arms(name, ts=ts):
            return sorted(t["arm"] for t in ts if name in t["sets"])

        assert arms("B") == ["adaptive"] * 6 + ["level0"] * 6
        assert arms("A") == ["adaptive"] * 3 + ["redraw"] * 3
        assert arms("both_heard") == ["adaptive"] * 3 + ["level0"] * 3  # 6 of the 9
        assert arms("both_missed") == ["adaptive"] * 2 + ["level0"] * 2  # all 4 there are
        # the adaptive clip of the value in both claims is one trial
        assert len(ts) == 12 + 6 - 1 + 6 + 4
        assert len({(t["value"], t["arm"]) for t in ts}) == len({t["id"] for t in ts}) == len(ts)
        for t in ts:
            if "both_heard" in t["sets"]:
                assert t["sets"] == ["both_heard"] and t["panel_heard"] == 1
            if "both_missed" in t["sets"]:
                assert t["sets"] == ["both_missed"] and t["panel_heard"] == 0
        assert all(t["clip_id"].endswith("|phone") for t in ts)


def test_a_run_not_scored_by_the_strict_panel_is_refused(run, tmp_path):
    with pytest.raises(SystemExit, match="strict"):
        build.load_run(make_run(tmp_path / "loose", strict_match=False))
    other = make_run(tmp_path / "single")
    rows = (other / "rows.jsonl").read_text().replace('"recogniser": "panel"', '"recogniser": "whisper"')
    (other / "rows.jsonl").write_text(rows)
    with pytest.raises(SystemExit, match="not by the panel"):
        build.load_run(other)


def test_a_second_run_adds_its_own_trials(run, tmp_path):
    second = make_run(tmp_path / "second-run", channel_noise=False)
    both = build.make_sets([run, second])["hi"]
    assert sum("B" in t["sets"] for t in both) == 24
    assert sum("both_heard" in t["sets"] for t in both) == 6  # the sample is per language, not per run
    assert len({t["id"] for t in both}) == len(both)


def test_the_order_is_random_and_fixed(run, sets):
    again = build.make_sets([run])
    assert again == sets
    ids = [t["id"] for t in sets["hi"]]
    assert ids != sorted(ids) and [t["utterance"] for t in sets["hi"]] != sorted(
        t["utterance"] for t in sets["hi"]
    )
    last = {}
    for i, t in enumerate(sets["hi"]):  # the clips of one line do not follow each other
        assert i - last.get(t["utterance"], -9) > 1
        last[t["utterance"]] = i


@pytest.mark.parametrize(
    ("kind", "value", "written", "want"),
    [
        ("amount", "3450", "₹3,450", "₹3,450"),
        ("amount", "415000", "₹4.15 lakh", "₹4,15,000 (4.15 lakh)"),
        ("amount", "10500000", "₹1.05 કરોડ", "₹1,05,00,000 (1.05 crore)"),
        ("amount", "123456", "₹1,23,456", "₹1,23,456"),
        ("amount", "4565.50", "₹4,565.50", "₹4,565.50"),
        ("date", "2027-02-06", "06/02/2027", "06 February 2027"),
        ("date", "0000-01-30", "30 January", "30 January"),
        ("time", "21:05", "रात्री 9:05 वाजता", "9:05 PM"),
        ("time", "00:10", "12:10 AM", "12:10 AM"),
        ("time", "12:55", "12:55 PM", "12:55 PM"),
        ("phone", "9844001177", "98440 01177", "98440 01177"),
        ("code", "BX90M3316", "BX-90M-3316", "BX-90M-3316"),
        ("name", "Anita Lobo", "Anita Lobo", "Anita Lobo"),
        ("quantity", "45", "45", "45 days"),
    ],
)
def test_the_value_as_shown(kind, value, written, want):
    span = {"kind": kind, "value": value, "char_start": 3, "char_end": 3 + len(written)}
    assert build.shown(span, f"In {written} days.") == want


# ---- blinding


def assert_blind(folder, names):
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    manifest = manifest_of(folder)
    assert set(manifest) == {"build", "sets"}
    for lang, one in manifest["sets"].items():
        assert set(one) == {"seconds", "trials"}
        for t in one["trials"]:
            assert set(t) == {"id", "clip", "kind", "shown"}
            assert key["trials"][t["id"]]["lang"] == lang
    asked = {}
    for t in key["trials"].values():  # one value looks the same whichever arm is played
        assert asked.setdefault(t["value"], t["shown"]) == t["shown"]
    files = [
        f for f in folder.rglob("*") if f.is_file() and f.name != "key.json" and "results" not in f.parts
    ]
    assert {f.name for f in files if f.suffix != ".mp3"} == {
        "index.html",
        "style.css",
        "app.js",
        "manifest.js",
    }
    assert {f"clips/{f.name}" for f in files if f.suffix == ".mp3"} == {
        t["clip"] for t in key["trials"].values()
    }
    words = {
        *ARMS,
        *names,
        "panel",
        "verdict",
        "recogniser",
        "whisper",
        "gemini",
        "sarvam",
        "bulbul",
        "both_",
        "calibration",
        "transcript",
        "key.js",
        "benchmark",
    }
    for f in files:
        text = f.name.lower().encode() + b"\n" + f.read_bytes().lower()
        for word in words:
            assert word.lower().encode() not in text, f"{f.name} holds {word!r}"
    for f in files:
        if f.suffix in (".html", ".js", ".css"):
            assert "http" not in f.read_text(encoding="utf-8"), f"{f.name} reaches outside"


@needs_ffmpeg
def test_nothing_but_the_key_names_an_arm_or_a_verdict(built):
    assert_blind(built, {"made-up-run", "SECRET-TRANSCRIPT", "hi-b0", "en-b0"})


@pytest.mark.skipif(not (SITE / "key.json").exists(), reason="site/check is not built")
def test_the_built_page_is_blind_too():
    runs = {t["run"] for t in json.loads((SITE / "key.json").read_text(encoding="utf-8"))["trials"].values()}
    assert_blind(SITE, runs)


@needs_ffmpeg
def test_the_build_is_the_same_twice(run, built, tmp_path):
    build.build([run], tmp_path / "again")
    for f in built.rglob("*"):
        if f.is_file():
            assert f.read_bytes() == (tmp_path / "again" / f.relative_to(built)).read_bytes(), f.name


# ---- the scorer


def key_and_answers(values):
    """values: (claim or sort, lang, {arm: (panel heard, answer)})."""
    trials, answers = {}, []
    for n, (name, lang, arms) in enumerate(values):
        for arm, (panel, answer) in arms.items():
            tid = f"t{n}{arm}"
            trials[tid] = {"arm": arm, "lang": lang, "value": f"v{n}", "sets": [name], "panel_heard": panel}
            if answer:
                answers.append(
                    {
                        "trial": tid,
                        "answer": answer,
                        "replays": n % 2,
                        "answered_at": f"2026-12-25T10:{n:02d}",
                    }
                )
    return {"build": "abc", "claims": build.CLAIMS, "trials": trials}, answers


def results(path, answers, build="abc", planned=None, session=None):
    session = session or path.stem
    data = {"build": build, "session": session, "planned": planned or len(answers), "answers": answers}
    path.write_text(json.dumps(data))
    return path


def cells(text, start, row):
    """The numbers of one row of the table that follows the line starting with `start`."""
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.strip().startswith(start))
    return next(line for line in lines[at + 1 :] if line.split()[:1] == [row]).split()[1:]


VALUES = [
    *[("B", "hi", {"adaptive": (1, "yes"), "level0": (0, "no")})] * 5,
    ("B", "hi", {"adaptive": (1, "yes"), "level0": (0, "unsure")}),
    ("B", "hi", {"adaptive": (0, "no"), "level0": (1, "yes")}),
    ("B", "gu", {"adaptive": (1, "yes"), "level0": (0, "yes")}),
    ("B", "gu", {"adaptive": (1, "unsure"), "level0": (0, "no")}),
    ("B", "gu", {"adaptive": (1, "yes"), "level0": (0, None)}),
    ("A", "gu", {"adaptive": (1, "yes"), "redraw": (0, "yes")}),
    ("both_heard", "hi", {"adaptive": (1, "yes")}),
    ("both_heard", "hi", {"level0": (1, "no")}),
    ("both_missed", "gu", {"level0": (0, "yes")}),
    ("both_missed", "gu", {"adaptive": (0, "unsure")}),
]


def test_mcnemar_is_exact_and_two_sided():
    assert scorer.mcnemar(0, 0) == 1
    assert scorer.mcnemar(3, 3) == 1
    assert scorer.mcnemar(6, 1) == scorer.mcnemar(1, 6) == pytest.approx(0.125)
    assert scorer.mcnemar(33, 16) == pytest.approx(0.021, abs=0.0005)  # the report's own figures
    assert scorer.mcnemar(6, 3) == pytest.approx(0.51, abs=0.005)


def test_the_scorer_counts(tmp_path):
    key, answers = key_and_answers(VALUES)
    rows, notes = scorer.load([results(tmp_path / "a.json", answers)], key)
    text = scorer.report(rows, notes, key)
    assert len(rows) == 25 and not notes
    # values, heard adaptive, heard level0, both, only adaptive, only level0, neither, p, then not sure
    # and the panel, each for adaptive and level0
    assert cells(text, "Claim B", "Hindi") == "7 6 1 0 6 1 0 0.125 0 1 6 1".split()
    assert cells(text, "Claim B", "Gujarati") == "2 1 1 1 0 0 1 1.000 1 0 2 0".split()
    assert cells(text, "Claim B", "All") == "9 7 2 1 6 1 1 0.125 1 1 8 1".split()
    assert "1 values have an answer for one arm only" in text
    assert cells(text, "Claim A", "All") == "1 1 1 1 0 0 0 1.000 0 0 1 0".split()
    # clips, agree, share, both heard, both not, panel missed and person heard, the reverse, of which not sure
    assert cells(text, "Person against panel", "All") == "25 20 (80%) 11 9 3 2 1".split()
    assert cells(text, "Person against panel", "redraw") == "1 0 (0%) 0 0 1 0 0".split()
    assert cells(text, "panel heard both", "All") == "2 1 1 0".split()
    assert cells(text, "panel missed both", "All") == "2 1 1 1".split()


def test_ticks_and_notes_are_counted_and_change_no_other_number(tmp_path):
    key, answers = key_and_answers(VALUES)
    plain = scorer.report(*scorer.load([results(tmp_path / "a.json", answers)], key), key)
    assert "Ticks:" not in plain  # a file made before the ticks existed prints as it did
    said = [dict(a) for a in answers]
    said[0] |= {"marks": ["pauses", "fast", "made-up"], "note": " too quick "}  # adaptive, yes
    said[1] |= {"marks": ["wrong"], "note": ""}  # level0, no
    said[2] |= {"marks": [], "note": "fine"}
    rows, notes = scorer.load([results(tmp_path / "b.json", said)], key)
    text = scorer.report(rows, notes, key)
    assert text.startswith(plain) and not notes
    # clips, any tick, too fast, pauses, wording, different value, with a note
    assert cells(text, "Ticks:", "All") == "25 2 1 1 0 1 2".split()
    assert cells(text, "Ticks:", "adaptive") == "13 1 1 1 0 0 2".split()
    assert cells(text, "Ticks:", "level0") == "11 1 0 0 0 1 0".split()
    assert "Hindi 1 | adaptive |  | yes | too fast, pauses | \"too quick\"" in text
    assert "Hindi 2 | level0 |  | no | different value" in text
    assert "Hindi 3 | adaptive |  | yes | no tick | \"fine\"" in text


@pytest.mark.skipif(not (SITE / "app.js").exists(), reason="site/check is not here")
def test_the_page_asks_for_ticks_but_never_needs_them():
    page = (SITE / "index.html").read_text(encoding="utf-8")
    code = (SITE / "app.js").read_text(encoding="utf-8")
    assert [m for m in scorer.MARKS if f'data-mark="{m}"' in page] == list(scorer.MARKS)
    assert page.index('id="marks"') < page.index('id="answers"')  # ticked before the answer, which moves on
    assert "marks: here.marks || []" in code and 'e.target === $("note")' in code
    for name in build.PAGE:  # the second page is the same page
        other = ROOT / "site/check-eleven-v3" / name
        assert not other.exists() or other.read_bytes() == (SITE / name).read_bytes(), name


def test_without_a_key_each_file_goes_to_the_page_it_was_made_on(tmp_path):
    key, answers = key_and_answers(VALUES)
    for folder, name in (("check", "abc"), ("check-other", "xyz"), ("listen", "abc")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "key.json").write_text(json.dumps(key | {"build": name}))
    (tmp_path / "bad.json").write_text("[]")
    files = [
        results(tmp_path / "a.json", answers[:3]),
        results(tmp_path / "b.json", answers[3:], build="xyz"),
        results(tmp_path / "c.json", answers, build="old"),
        tmp_path / "bad.json",
    ]
    pages, notes = scorer.by_page(files, tmp_path)
    assert [(folder.name, k["build"], [f.name for f in mine]) for folder, k, mine in pages] == [
        ("check", "abc", ["a.json"]),
        ("check-other", "xyz", ["b.json"]),
    ]
    assert len(notes) == 2 and "c.json: made on build old" in notes[0]
    assert "bad.json: not a results" in notes[1]
    assert scorer.by_page(files[2:], tmp_path)[0] == []


def test_the_scorer_says_what_it_leaves_out(tmp_path):
    key, answers = key_and_answers(VALUES)
    first, rest = answers[:4], answers[4:]
    changed = [{**first[0], "answer": "no", "answered_at": "2026-12-26"}]
    broken = [{**rest[0], "answer": "audio_error"}, {**rest[1], "trial": "tnone"}]
    (tmp_path / "bad.json").write_text("{}")
    paths = [
        results(tmp_path / "a.json", first, planned=9),
        results(tmp_path / "b.json", first + changed + broken),
        results(tmp_path / "old.json", rest, build="xyz"),
        tmp_path / "bad.json",
    ]
    rows, notes = scorer.load(paths, key)
    assert [r["trial"] for r in rows] == [
        a["trial"] for a in sorted(first, key=lambda a: (a["answered_at"], a["trial"]))
    ]
    assert (
        next(r for r in rows if r["trial"] == first[0]["trial"])["answer"] == "yes"
    )  # the first answer stands
    said = "\n".join(notes)
    for part in (
        "a.json: 4 of 9",
        "old.json: made on build xyz",
        "bad.json: not a results file",
        "5 repeated",
        "1 clips did not play",
        "1 answers not in the key",
    ):
        assert part in said


def test_an_early_file_of_a_sitting_does_not_beat_the_finished_one(tmp_path):
    key, answers = key_and_answers(VALUES)
    early = [{**answers[0], "answer": "no"}, answers[1]]
    late = [{**answers[0], "answered_at": "2026-12-26"}, *answers[1:]]  # changed with "Change my last answer"
    paths = [
        results(tmp_path / "early.json", early, planned=25, session="s"),
        results(tmp_path / "late.json", late, session="s"),
    ]
    for order in (paths, paths[::-1]):
        rows, notes = scorer.load(order, key)
        assert len(rows) == 25 and len(notes) == 1 and "same sitting" in notes[0]
        assert next(r for r in rows if r["trial"] == answers[0]["trial"])["answer"] == "yes"


@needs_ffmpeg
def test_a_built_key_and_a_page_shaped_file_score_end_to_end(built, tmp_path, capsys, monkeypatch):
    trials = manifest_of(built)["sets"]["hi"]["trials"]
    answers = [
        {"trial": t["id"], "answer": "yes", "replays": 0, "answered_at": f"{i:03d}"}
        for i, t in enumerate(trials)
    ]
    path = results(tmp_path / "hi.json", answers, build=manifest_of(built)["build"])
    monkeypatch.setattr("sys.argv", ["score_check.py", str(path), "--key", str(built / "key.json")])
    scorer.main()
    out = capsys.readouterr().out
    assert cells(out, "Claim B", "Hindi")[:7] == "6 6 6 6 0 0 0".split()
    assert cells(out, "Claim A", "Hindi")[:7] == "3 3 3 3 0 0 0".split()
