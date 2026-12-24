"""The dictation page: what it asks, that nothing it loads gives away the arm or the answer, the scorer."""

import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build, scorer = script("build_dictation"), script("score_dictation")


def value(kind, written, answer, ask=True):
    return {"kind": kind, "written": written, "ask": ask, "answer": answer}


# (language, text, values). The same lines twice a language, one in each arm.
LINES = [
    ("hi", "गाड़ी KA 03 ZT 9090 आ गई है।", [value("code", "KA 03 ZT 9090", "KA03ZT9090")]),
    (
        "hi",
        "कुल ₹4,565.50 देने हैं, फ़ोन 98440 01177 पर करें।",
        [value("amount", "₹4,565.50", "4565.50"), value("phone", "98440 01177", "9844001177")],
    ),
    (
        "gu",
        "કામ 3:15 વાગ્યે શરૂ થશે અને 4.5 કલાક ચાલશે.",
        [value("time", "3:15", "15:15"), value("quantity", "4.5", "4.5")],
    ),
    (
        "en",
        "Your visit is on 06/02/2027. Call 98440 01177, or 91234 50078 after six.",
        [
            value("date", "06/02/2027", "2027-02-06"),
            value("phone", "98440 01177", "9844001177", ask=False),
            value("phone", "91234 50078", "9123450078"),
        ],
    ),
]


def make_pilot(folder, **change):
    """A manifest of the agreed shape, with a short tone for every clip."""
    (folder / "audio").mkdir(parents=True)
    lines = []
    for arm in ("plain", "delivery"):
        for lang, text, values in LINES:
            name, clips = f"{lang}-d{len(lines) + 1:02d}", {}
            for n, one in enumerate(("plain", "text", "delivery")):
                clips[one] = f"audio/{name}.{one}.phone.flac"
                tone = 0.1 * np.sin(np.arange(2400) * (0.1 + 0.01 * len(lines) + 0.003 * n))
                sf.write(folder / clips[one], tone, 8000)
            lines.append(
                {
                    "id": name,
                    "lang": lang,
                    "text": text,
                    "play_arm": arm,
                    "clips": clips,
                    "values": [{"index": i} | v for i, v in enumerate(values)],
                    "sent": {"delivery": "SENT-TEXT"},
                }
            )
    m = {
        "format": "delivery-pilot/1",
        "run": "made-up-run",
        "provider": "sarvam",
        "model": "bulbul:v4-flash",
        "channel": "phone",
        "seed": 1,
        "lines": lines,
    } | change
    (folder / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    return folder / "manifest.json"


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    return make_pilot(tmp_path_factory.mktemp("pilot") / "p")


@pytest.fixture(scope="module")
def built(pilot, tmp_path_factory):
    out = tmp_path_factory.mktemp("page") / "dictate"
    build.build(pilot, out)
    return out


def page_of(folder):
    text = (folder / "manifest.js").read_text(encoding="utf-8")
    return json.loads(text.removeprefix("window.DICTATION = ").rstrip().removesuffix(";"))


def key_of(folder):
    return json.loads((folder / "key.json").read_text(encoding="utf-8"))


# ---- what is asked


@needs_ffmpeg
def test_each_line_is_one_trial_of_its_own_arm(pilot, built):
    lines = {x["id"]: x for x in json.loads(pilot.read_text(encoding="utf-8"))["lines"]}
    key, page = key_of(built), page_of(built)
    assert sorted(t["line"] for t in key["trials"].values()) == sorted(lines)
    for lang, one in page["sets"].items():
        for t in one["trials"]:
            k = key["trials"][t["id"]]
            assert k["lang"] == lang and k["arm"] == lines[k["line"]]["play_arm"]
            assert k["source"] == lines[k["line"]]["clips"][k["arm"]]
            assert [f["kind"] for f in t["fields"]] == [v["kind"] for v in k["values"]]
            assert (built / t["clip"]).stat().st_size > 500
    assert not page["sets"]["mr"]["trials"]


@needs_ffmpeg
def test_only_asked_values_get_a_field_and_the_label_says_which(built):
    key, page = key_of(built), page_of(built)
    asked = {key["trials"][t["id"]]["line"]: t["fields"] for s in page["sets"].values() for t in s["trials"]}
    assert asked["en-d04"] == [{"kind": "date"}, {"kind": "phone", "nth": 2, "of": 2}]
    assert asked["gu-d03"] == [{"kind": "time"}, {"kind": "quantity", "unit": "hours"}]
    assert asked["hi-d02"] == [{"kind": "amount"}, {"kind": "phone"}]


@pytest.mark.parametrize(
    ("written", "text", "unit"),
    [
        ("4.5", "It takes 4.5 hours.", "hours"),
        ("4.5 hours", "It takes 4.5 hours.", "hours"),
        ("7.5", "काम 7.5 घंटे चलेगा", "hours"),
        ("२.५", "काम २.५ तासांत होईल", "hours"),
        ("45", "45 દિવસ બાકી", "days"),
        ("5", "दिन में 5 दिनांक", None),
        ("5", "5 boxes and 5 hours", None),  # twice in the line: not clear which
        ("5", "Bring 5.", None),
    ],
)
def test_the_unit_of_a_quantity(written, text, unit):
    assert build.unit_of({"written": written}, text) == unit


@needs_ffmpeg
def test_the_build_and_the_order_follow_the_seed(pilot, built, tmp_path):
    build.build(pilot, tmp_path / "again")
    for f in built.rglob("*"):
        if f.is_file():
            assert f.read_bytes() == (tmp_path / "again" / f.relative_to(built)).read_bytes(), f.name
    m = json.loads(pilot.read_text(encoding="utf-8"))
    m["lines"] = [m["lines"][0] | {"id": f"hi-d{i:02d}"} for i in range(12)]

    def order(seed):
        return [t["line"]["id"] for t in build.make_sets(m | {"seed": seed})["hi"]]

    assert order(1) == order(1) != order(2)
    assert order(1) != sorted(order(1))


def broken_manifests():
    def change(**kw):
        return lambda line: line | kw

    yield "format is 'other'", {"format": "other"}, None
    yield "no lines", {"lines": []}, None
    yield "is not there", {}, change(clips={"plain": "audio/none.flac"})
    yield "outside", {}, change(clips={"plain": "../../secret.flac"})
    yield "no clip for", {}, change(play_arm="other")
    yield "language 'ta'", {}, change(lang="ta")
    yield "no value to ask", {}, change(values=[])
    for kind, answer in (
        ("code", "KA 03"),
        ("amount", "4,565.5"),
        ("date", "6/2/2027"),
        ("time", "3:15 PM"),
        ("phone", "98440 01177"),
        ("quantity", "4.5 hours"),
        ("name", "Anita"),
    ):
        yield "not in the agreed form", {}, change(values=[{"index": 0} | value(kind, "x", answer)])


@pytest.mark.parametrize(("says", "top", "line"), list(broken_manifests()))
def test_a_manifest_in_another_form_is_refused(tmp_path, says, top, line):
    path = make_pilot(tmp_path / "p", **top)
    if line:
        m = json.loads(path.read_text(encoding="utf-8"))
        m["lines"][0] = line(m["lines"][0])
        path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SystemExit, match=re.escape(says)):
        build.build(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_no_manifest_says_so(tmp_path):
    with pytest.raises(SystemExit, match="not there"):
        build.build(tmp_path / "manifest.json", tmp_path / "out")


# ---- blinding


@needs_ffmpeg
def test_nothing_the_page_loads_gives_away_the_arm_or_the_answer(pilot, built):
    m, page = json.loads(pilot.read_text(encoding="utf-8")), page_of(built)
    assert set(page) == {"build", "sets"}
    for one in page["sets"].values():
        assert set(one) == {"seconds", "trials"}
        for t in one["trials"]:
            assert set(t) == {"id", "clip", "fields"}
            assert all(set(f) <= {"kind", "unit", "nth", "of"} for f in t["fields"])
    files = [f for f in built.rglob("*") if f.is_file() and f.name != "key.json"]
    assert {f.name for f in files if f.suffix != ".mp3"} == {
        "index.html",
        "style.css",
        "app.js",
        "manifest.js",
    }
    clips = {t["clip"] for one in page["sets"].values() for t in one["trials"]}
    assert {f"clips/{f.name}" for f in files if f.suffix == ".mp3"} == clips
    words = {
        "plain",
        "delivery",
        "play_arm",
        "key.js",
        "sarvam",
        "bulbul",
        "made-up-run",
        "SENT-TEXT",
        *(x["id"] for x in m["lines"]),
    }
    for f in files:
        content = f.name.lower().encode() + b"\n" + f.read_bytes().lower()
        for word in words:
            assert word.lower().encode() not in content, f"{f.name} holds {word!r}"
    said = {v[k] for x in m["lines"] for v in x["values"] for k in ("written", "answer")}
    said |= {x["text"] for x in m["lines"]}
    for f in files:
        if f.suffix != ".mp3":
            content = f.read_text(encoding="utf-8")
            assert "http" not in content, f"{f.name} reaches outside"
            # a short answer such as 4.5 can be a size in the style sheet; in the manifest it would be a leak
            for s in said if f.name == "manifest.js" else {s for s in said if len(s) > 4}:
                assert s not in content, f"{f.name} holds {s!r}"


# ---- reading what was typed


@pytest.mark.parametrize(
    ("kind", "typed", "answer"),
    [
        ("code", "ka 03 zt-9090", "KA03ZT9090"),
        ("code", "KA०३ZT९०९०", "KA03ZT9090"),
        ("code", "KA૦૩ZT૯૦૯૦", "KA03ZT9090"),
        ("phone", "98440-01177", "9844001177"),
        ("phone", "+91 98440 01177", "9844001177"),
        ("phone", "098440 01177", "9844001177"),
        ("phone", "९८४४० ०११७७", "9844001177"),
        ("phone", "૯૮૪૪૦૦૧૧૭૭", "9844001177"),
        ("amount", "4565.5", "4565.50"),
        ("amount", "₹4,565.50", "4565.50"),
        ("amount", "Rs. 4565.50/-", "4565.50"),
        ("amount", "4565.50 rupees", "4565.50"),
        ("amount", "४,५६५.५० रुपये", "4565.50"),
        ("amount", "૪૫૬૫.૫૦ રૂપિયા", "4565.50"),
        ("amount", "415000", "415000.00"),
        ("amount", "4.15 lakh", "415000.00"),
        ("amount", "4.15 लाख", "415000.00"),
        ("date", {"day": "6", "month": "2", "year": "2027"}, "2027-02-06"),
        ("date", {"day": "૦૬", "month": "2", "year": "૨૭"}, "2027-02-06"),
        ("date", "०६/०२/२०२७", "2027-02-06"),
        ("date", "6 Feb 2027", "2027-02-06"),
        ("date", "2027-02-06", "2027-02-06"),
        ("date", {"day": "30", "month": "1", "year": ""}, "0000-01-30"),
        ("date", {"day": "30", "month": "1", "year": "2027"}, "0000-01-30"),
        ("time", {"hour": "3", "minute": "15", "half": "PM"}, "15:15"),
        ("time", {"hour": "15", "minute": "15", "half": ""}, "15:15"),
        ("time", {"hour": "15", "minute": "15", "half": "PM"}, "15:15"),
        ("time", {"hour": "૩", "minute": "૧૫", "half": "PM"}, "15:15"),
        ("time", {"hour": "12", "minute": "10", "half": "AM"}, "00:10"),
        ("time", {"hour": "12", "minute": "55", "half": "PM"}, "12:55"),
        ("time", {"hour": "7", "minute": "", "half": "PM"}, "19:00"),
        ("time", "3:15 p.m.", "15:15"),
        ("time", "१५:१५", "15:15"),
        ("quantity", "4.50", "4.5"),
        ("quantity", "४.५", "4.5"),
        ("quantity", "૪.૫ કલાક", "4.5"),
        ("quantity", "4 ½", "4.5"),
        ("quantity", "4:30", "4.5"),
        ("quantity", "10", "10"),
    ],
)
def test_right_however_it_is_typed(kind, typed, answer):
    assert scorer.right(kind, typed, answer)


@pytest.mark.parametrize(
    ("kind", "typed", "answer"),
    [
        ("code", "KA03ZT909O", "KA03ZT9090"),  # the letter O is not a zero
        ("code", "", "KA03ZT9090"),
        ("phone", "984400117", "9844001177"),
        ("phone", "९८४४० ०११७८", "9844001177"),
        ("amount", "4565", "4565.50"),
        ("amount", "4565.05", "4565.50"),
        ("amount", "about 4565.50", "4565.50"),
        ("amount", ".", "4565.50"),
        ("date", {"day": "2", "month": "6", "year": "2027"}, "2027-02-06"),
        ("date", {"day": "6", "month": "2", "year": ""}, "2027-02-06"),
        ("date", {"day": "", "month": "", "year": ""}, "2027-02-06"),
        ("date", {"day": "", "month": "1", "year": ""}, "0000-01-30"),
        ("time", {"hour": "3", "minute": "15", "half": "AM"}, "15:15"),
        ("time", {"hour": "3", "minute": "15", "half": ""}, "15:15"),
        ("time", {"hour": "", "minute": "15", "half": "PM"}, "15:15"),
        ("quantity", "5.5", "4.5"),
        ("quantity", "four", "4.5"),
    ],
)
def test_wrong_is_wrong(kind, typed, answer):
    assert not scorer.right(kind, typed, answer)


# ---- the scorer


def made_up():
    """A key and answers: (line, arm, lang, [(kind, answer, first, final)], replays, pace, person, note).
    None as typed is the tick "Could not catch it"."""
    rows = [
        ("hi-1", "plain", "hi", [("code", "AB12", None, "AB12")], 1, "too fast", "no", "बहुत तेज़, no pause"),
        ("hi-2", "delivery", "hi", [("code", "CD34", "cd 34", "cd 34")], 0, "about right", "yes", ""),
        (
            "hi-3",
            "plain",
            "hi",
            [("amount", "10.50", "10.5", "10.5"), ("phone", "9844001177", "98", "98")],
            1,
            "too fast",
            "yes",
            "",
        ),
        (
            "en-1",
            "delivery",
            "en",
            [("amount", "20.00", "20", "20"), ("phone", "9844001177", "", None)],
            1,
            "too slow",
            "no",
            "a seam before the number",
        ),
    ]
    trials, answers = {}, []
    for n, (line, arm, lang, values, replays, pace, person, note) in enumerate(rows):
        trials[f"d{n}"] = {
            "line": line,
            "arm": arm,
            "lang": lang,
            "values": [
                {"index": i, "kind": k, "written": a, "answer": a} for i, (k, a, _, _) in enumerate(values)
            ],
        }
        answers.append(
            {
                "trial": f"d{n}",
                "status": "answered",
                "replays": replays,
                "pace": pace,
                "person": person,
                "note": note,
                "answered_at": f"2026-12-26T10:{n:02d}",
                "fields": [
                    {
                        "first": f or "",
                        "first_filled": bool(f),
                        "first_missed": f is None,
                        "final": e or "",
                        "missed": e is None,
                    }
                    for _, _, f, e in values
                ],
            }
        )
    return {"build": "abc", "run": "pilot-1", "trials": trials}, answers


def results(path, answers, build="abc", planned=None, session=None):
    path.write_text(
        json.dumps(
            {
                "format": "dictation/1",
                "build": build,
                "session": session or path.stem,
                "planned": planned or len(answers),
                "answers": answers,
            }
        )
    )
    return path


def cells(text, start, row):
    """The numbers of one row of the table that follows the line starting with `start`."""
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith(start))
    line = next(x for x in lines[at + 1 :] if x.strip().startswith(row + "  "))
    return [int(n) for n in line.strip().removeprefix(row).split()]


def score(tmp_path, answers, key, signal="Median length of `delivery` against `plain`: 1.41 times (n = 32)"):
    (tmp_path / "signal.md").write_text(
        f"# Signal\n\nmedian length at most 1.6 times: delivery, plain\n{signal}\n"
    )
    clips, notes = scorer.load([results(tmp_path / "a.json", answers)], key)
    return scorer.report(clips, notes, key, tmp_path / "signal.md")


def test_the_scorer_counts(tmp_path):
    key, answers = made_up()
    text = score(tmp_path, answers, key)
    # clips, values, typed first, right first, right end, not caught, replayed, three paces, person yes, no
    assert cells(text, "By arm", "plain") == [2, 3, 2, 1, 2, 0, 2, 2, 0, 0, 1, 1]
    assert cells(text, "By arm", "delivery") == [2, 3, 2, 2, 2, 1, 1, 0, 1, 1, 1, 1]
    assert cells(text, "By kind", "code, plain") == [1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1]
    assert cells(text, "By kind", "phone, delivery") == [1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1]
    assert cells(text, "By language", "Hindi, plain") == cells(text, "By arm", "plain")
    assert cells(text, "By language", "English, plain") == [0] * 12
    assert "date, " not in text and "Gujarati" not in text and "p-value" not in text


def test_wrong_answers_and_notes_are_all_listed(tmp_path):
    key, answers = made_up()
    text = score(tmp_path, answers, key)
    wrong = text.split("Every value not right after the first play\n")[1].split("\n\n")[0].splitlines()[1:]
    assert [re.split(r"\s{2,}", x.strip()) for x in wrong] == [
        ["en-1", "delivery", "phone", "(empty)", "(empty) [could not catch]", "9844001177", "no"],
        ["hi-1", "plain", "code", "(empty) [could not catch]", "AB12", "AB12", "yes"],
        ["hi-3", "plain", "phone", "98", "98", "9844001177", "no"],
    ]
    assert "hi-1 (plain): बहुत तेज़, no pause" in text
    assert "en-1 (delivery): a seam before the number" in text


def test_the_rule_part_by_part(tmp_path):
    key, answers = made_up()
    text = score(tmp_path, answers, key)
    assert "delivery 2 of 3, plain 1 of 3. HELD" in text
    assert "delivery 0 of 2, plain 2 of 2. HELD" in text
    assert "1.41 times. HELD" in text and "Result: all three held." in text

    text = score(tmp_path, answers, key, "Median length of delivery against plain: 1.72 times")
    assert "1.72 times. NOT HELD" in text and "part 3 not held. Stop." in text

    text = score(tmp_path, answers, key, "nothing of use")
    assert "not available" in text and "open until part 3 is known" in text

    level = [a | {"pace": "too fast"} for a in answers[:3]]  # equal is not fewer; one clip has no answer
    text = score(tmp_path, level, key)
    assert "delivery 1 of 1, plain 1 of 3. NOT HELD" in text  # one value each
    assert "delivery 1 of 1, plain 2 of 2. HELD" in text
    assert "Not final: 1 of 4 clips have no answer." in text and "part 1 not held" in text

    clips, notes = scorer.load([results(tmp_path / "a.json", answers)], key)
    assert "is not there" in scorer.report(clips, notes, key, tmp_path / "none.md")


def test_the_scorer_says_what_it_leaves_out(tmp_path):
    key, answers = made_up()
    late = answers[0] | {"answered_at": "2026-12-27", "pace": "too slow"}
    silent = answers[2] | {"status": "audio_error"}
    (tmp_path / "bad.json").write_text("{}")
    (tmp_path / "list.json").write_text("[]")
    paths = [
        results(tmp_path / "early.json", answers[:1], planned=4, session="s"),
        results(tmp_path / "full.json", [answers[0], answers[1], silent], planned=4, session="s"),
        results(tmp_path / "second.json", [late, answers[3] | {"trial": "none"}]),
        results(tmp_path / "old.json", answers, build="xyz"),
        tmp_path / "bad.json",
        tmp_path / "list.json",
    ]
    for order in (paths, paths[::-1]):
        clips, notes = scorer.load(order, key)
        assert [(c["line"], c["pace"]) for c in clips] == [("hi-1", "too fast"), ("hi-2", "about right")]
        said = "\n".join(notes)
        for part in (
            "same sitting",
            "full.json: 3 of 4",
            "old.json: made on build xyz",
            "bad.json: not a dictation",
            "list.json: not a dictation",
            "hi-3 (plain): did not play",
            "1 repeated",
            "1 answers not in the key",
        ):
            assert part in said


@needs_ffmpeg
def test_a_built_key_and_a_page_shaped_file_score_end_to_end(built, tmp_path, capsys, monkeypatch):
    key, answers = key_of(built), []
    for n, (tid, t) in enumerate(key["trials"].items()):
        fields = []
        for v in t["values"]:
            typed = v["written"]
            if v["kind"] == "time":
                typed = {"hour": "3", "minute": "15", "half": "PM"}
            if v["kind"] == "date":
                typed = {"day": "6", "month": "2", "year": "2027"}
            fields.append(
                {"first": typed, "first_filled": True, "first_missed": False, "final": typed, "missed": False}
            )
        answers.append(
            {
                "trial": tid,
                "status": "answered",
                "replays": 0,
                "fields": fields,
                "pace": "about right",
                "person": "yes",
                "note": "",
                "response_ms": 9000,
                "answered_at": f"{n:03d}",
            }
        )
    path = results(tmp_path / "all.json", answers, build=key["build"])
    monkeypatch.setattr("sys.argv", ["score_dictation.py", str(path), "--key", str(built / "key.json")])
    scorer.main()
    out = capsys.readouterr().out
    for arm in ("plain", "delivery"):
        assert cells(out, "By arm", arm) == [4, 7, 7, 7, 7, 0, 0, 0, 4, 0, 4, 0]
    assert "part 1 and 2 not held" in out  # equal is not more
